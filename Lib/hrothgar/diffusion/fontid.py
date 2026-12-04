"""Factorized (codepoint, font-ID) conditional diffusion — VecFusion's
"incomplete fonts" recipe.

For the in-corpus "fill-in-the-library" task, the font style is a *discrete
name*, not pixels.  We therefore condition the denoiser on two learned lookup
embeddings, both injected into the time embedding:

* one-hot codepoint -> ``g``
* one-hot font style -> ``f``

There is no exemplar encoder and no cross-attention.  The font's style is a
*discrete identity* that is factorized into a family lookup (shared by every
weight of the family, and therefore collapse-proof) plus additive weight and
style (upright/italic) offsets.  This ties a family's members together while
keeping them distinct, and lets the model learn "bold is regular but heavier"
across families rather than memorizing each weight independently.

The key difference from Phase 1's ``(codepoint x ROND)`` single class is the
**factorization**: codepoint and style are separate embeddings, so the model
learns "style -> family + weight + italic" and "codepoint -> content" as
reusable directions and composes them, rather than memorizing each pair.
"""

from __future__ import annotations

from random import random

import torch
import torch.nn.functional as F
from denoising_diffusion_pytorch.classifier_free_guidance import (
    Downsample,
    PreNorm,
    Residual,
    ResnetBlock,
    SinusoidalPosEmb,
    Upsample,
    cosine_beta_schedule,
    default,
    extract,
    linear_beta_schedule,
    normalize_to_neg_one_to_one,
    unnormalize_to_zero_to_one,
)
from torch import nn
from torch.utils.checkpoint import checkpoint

from hrothgar.diffusion.attention import SDPAAttention
from hrothgar.diffusion.config import GEOMETRY_SNR_GAMMA, FontIdDiffusionConfig
from hrothgar.render import (
    DESCENDER_SNAP_EPSILON,
    GEOMETRY_NAMES,
    GEOMETRY_SPEC,
)
from hrothgar.utils import SaveLoadModel


# Gradient checkpointing recomputes each block's activations during backward
# instead of storing them, cutting the UNet's activation memory ~3x at ~20-30%
# extra compute.  This is what lets batch sizes above ~32 fit in GPU memory for
# a dim=128, 4-level UNet.
GRADIENT_CHECKPOINTING = True


def _checkpoint(fn, *args):
    """Run ``fn(*args)`` under non-reentrant gradient checkpointing."""
    if GRADIENT_CHECKPOINTING:
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _apply_activation(raw: torch.Tensor, activation: str) -> torch.Tensor:
    """Apply the geometry head's per-output activation."""
    return torch.sigmoid(raw) if activation == "sigmoid" else torch.tanh(raw)


def _decode_geometry(raw: torch.Tensor) -> torch.Tensor:
    """Decode ``(B, 5)`` raw head logits to em-unit geometry values."""
    cols = []
    for i, (_, activation, scale) in enumerate(GEOMETRY_SPEC):
        cols.append(_apply_activation(raw[:, i], activation) * scale)
    return torch.stack(cols, dim=1)


class FontIdConditionalUnet(nn.Module):
    """Denoiser UNet conditioned on codepoint and font embeddings.

    Mirrors the library's class-conditional UNet, but with *two* learned
    embeddings concatenated as the "class" conditioning alongside the time
    embedding.
    """

    def __init__(
        self,
        dim: int,
        num_codepoints: int,
        num_families: int,
        num_style_buckets: int = 2,
        image_size: int = 128,
        dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        channels: int = 1,
        attn_dim_head: int = 32,
        style_emb_dim: int = 1024,
        self_condition: bool = False,
        geometry_std: tuple[float, ...] | None = None,
        cond_mlp_hidden: int | None = None,
    ) -> None:
        super().__init__()
        # Per-label standard deviations of the geometry labels, used to
        # normalise the geometry loss so each label contributes equally
        # regardless of its natural magnitude (e.g. scale_x ~1.5 vs descender
        # depth ~0.01).  None = raw MSE.
        if geometry_std is not None:
            self.register_buffer(
                "geometry_std", torch.tensor(geometry_std, dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "geometry_std", torch.ones(len(GEOMETRY_SPEC), dtype=torch.float32)
            )
        self.channels = channels
        self.out_dim = channels
        self.self_condition = self_condition
        self.attn_dim_head = attn_dim_head

        # With self-conditioning the denoiser also receives its own predicted
        # x0 from the previous step, concatenated channel-wise with x.
        input_channels = channels * (2 if self_condition else 1)
        self.init_conv = nn.Conv2d(input_channels, dim, 7, padding=3)

        dims = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        num_resolutions = len(in_out)

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.codepoint_emb = nn.Embedding(num_codepoints, time_dim)
        # Style is a discrete family identity (shared across roman/italic) plus a
        # learned per-style embedding (the shared, predictable "italic
        # convention") plus a per-family italic residual.  The residual lets each
        # family express *how it does italic* — slant angle, which terminals
        # change — on top of the shared italic transform.
        #
        # The style embeddings are wider than the content embedding and decoupled
        # from ``time_dim``: content stays at ``time_dim`` (part of the diffusion
        # conditioning), while style gets its own ``style_emb_dim`` so fine family
        # identity isn't squeezed through the time-embedding bottleneck.
        self.family_emb = nn.Embedding(num_families, style_emb_dim)
        self.style_emb = nn.Embedding(num_style_buckets, style_emb_dim)
        self.italic_family_emb = nn.Embedding(num_families, style_emb_dim)
        cond_dim = time_dim + style_emb_dim  # codepoint + style, concatenated
        self.cond_dim = cond_dim
        # Shared conditioning projection.  When ``cond_mlp_hidden`` is set, the
        # full (time, class) conditioning is folded into a compact vector once,
        # and each ResnetBlock's FiLM becomes a small expansion from it.  This
        # replaces ~20 duplicate ``Linear(time+class -> 2*dim_out)`` projections
        # (which capacity analysis showed sitting at ~2-4% utilization) with one
        # shared projection + a tiny per-block expansion.
        if cond_mlp_hidden is not None and cond_mlp_hidden > 0:
            self.cond_proj = nn.Sequential(
                nn.SiLU(), nn.Linear(time_dim + cond_dim, cond_mlp_hidden)
            )
            res_time_dim, res_class_dim = 0, cond_mlp_hidden
        else:
            self.cond_proj = None
            res_time_dim, res_class_dim = time_dim, cond_dim
        # Learned null conditioning for classifier-free guidance: replaces the
        # whole (codepoint, style) conditioning on dropped samples.
        self.null_cond = nn.Parameter(torch.randn(cond_dim))
        # A glyph encoder condenses the *specific* generated glyph (the one the
        # denoiser actually produced) into a low-dimensional "mode" vector, so
        # the geometry head can answer "what bbox/advance does THIS glyph need
        # in this font?" rather than trying to guess the construction from the
        # conditioning alone.  The glyph image is the crop-to-ink normalized
        # rendering in [0, 1], so its aspect ratio / em extent are *not* in the
        # image — those magnitudes still come from the font conditioning; the
        # mode vector only disambiguates which construction was drawn.
        self.mode_dim = time_dim
        self.glyph_encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, self.mode_dim),
            nn.GELU(),
            nn.Linear(self.mode_dim, self.mode_dim),
        )
        # Per-(codepoint, font, glyph-mode) geometry regression head: predicts
        # the five em-unit labels (scale_x, scale_y, left_sidebearing,
        # descender_depth, advance) needed to place the generated glyph back on
        # the baseline.
        self.geometry_head = nn.Sequential(
            nn.Linear(cond_dim + self.mode_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, len(GEOMETRY_SPEC)),
        )

        resnet_block = lambda din, dout: ResnetBlock(
            din, dout, time_emb_dim=res_time_dim, classes_emb_dim=res_class_dim
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            res = image_size // (2**ind)
            attn = self._spatial_attention(dim_in, res)
            self.downs.append(
                nn.ModuleList(
                    [
                        resnet_block(dim_in, dim_in),
                        resnet_block(dim_in, dim_in),
                        attn,
                        (
                            Downsample(dim_in, dim_out)
                            if not is_last
                            else nn.Conv2d(dim_in, dim_out, 3, padding=1)
                        ),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block1 = resnet_block(mid_dim, mid_dim)
        self.mid_attn = self._mid_attention(mid_dim)
        self.mid_block2 = resnet_block(mid_dim, mid_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            res = image_size // (2 ** (num_resolutions - 1 - ind))
            attn = self._spatial_attention(dim_out, res)
            self.ups.append(
                nn.ModuleList(
                    [
                        resnet_block(dim_out + dim_in, dim_out),
                        resnet_block(dim_out + dim_in, dim_out),
                        attn,
                        (
                            Upsample(dim_out, dim_in)
                            if not is_last
                            else nn.Conv2d(dim_out, dim_in, 3, padding=1)
                        ),
                    ]
                )
            )

        self.final_res_block = resnet_block(dim * 2, dim)
        self.final_conv = nn.Conv2d(dim, channels, 1)

    def _spatial_attention(self, dim: int, res: int) -> nn.Module:
        """Full SDPA attention at 32×32 and 16×16; conv-only elsewhere.

        Global context at these two resolutions coordinates alignment (stem
        straightness, arm height, bilateral symmetry).  Finer stages are conv-only
        because their job is local detail, not long-range coordination.
        """
        if res not in (32, 16):
            return nn.Identity()
        return Residual(PreNorm(dim, SDPAAttention(dim, dim_head=self.attn_dim_head)))

    def _mid_attention(self, dim: int) -> nn.Module:
        """Full SDPA attention at the mid block (the coarsest resolution)."""
        return Residual(PreNorm(dim, SDPAAttention(dim, dim_head=self.attn_dim_head)))

    def _cond(
        self,
        codepoint: torch.Tensor,
        font_meta: torch.Tensor,
        cond_drop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Concatenated codepoint + factorized style conditioning embedding.

        ``font_meta`` is ``(B, 2)`` float32: ``[family_id, style]`` where
        ``family_id`` and ``style`` are integer indices (``style`` 0 = roman,
        1 = italic).

        ``cond_drop`` is an optional ``(B,)`` bool mask; where ``True`` the
        entire conditioning is replaced with the learned null embedding (used
        for classifier-free guidance).
        """
        family_id = font_meta[:, 0].long()
        style = font_meta[:, 1].long()
        italic = (style == 1).float().unsqueeze(-1)
        f = (
            self.family_emb(family_id)
            + self.style_emb(style)
            + self.italic_family_emb(family_id) * italic
        )
        c = torch.cat([self.codepoint_emb(codepoint), f], dim=-1)
        if cond_drop is not None:
            c = torch.where(cond_drop.unsqueeze(-1), self.null_cond, c)
        return c

    def predict_geometry(
        self,
        codepoint: torch.Tensor,
        font_meta: torch.Tensor,
        glyph: torch.Tensor,
        snap: bool = True,
    ) -> torch.Tensor:
        """Predict the five geometry labels (em units) for ``glyph``.

        ``glyph`` is the crop-to-ink normalized glyph ``(B, 1, H, W)`` in
        ``[0, 1]`` — either the generated glyph at inference, or the ground-truth
        glyph during training.  The font conditioning supplies the em-scale
        conventions; the glyph disambiguates which construction was drawn.

        ``snap`` rounds predicted descender depths within
        :data:`~hrothgar.render.DESCENDER_SNAP_EPSILON` of zero to
        exactly zero, so text faces achieve absolute baseline alignment.  It is
        on by default for inference and off for the training loss.
        """
        cond = self._cond(codepoint, font_meta)  # (B, cond_dim)
        mode = self.glyph_encoder(glyph)  # (B, mode_dim)
        raw = self.geometry_head(torch.cat([cond, mode], dim=-1))
        out = _decode_geometry(raw)  # (B, 5) em units
        if snap:
            idx = GEOMETRY_NAMES.index("descender_depth")
            dd = out[:, idx : idx + 1]
            snapped = torch.where(
                torch.abs(dd) < DESCENDER_SNAP_EPSILON, torch.zeros_like(dd), dd
            )
            out = torch.cat([out[:, :idx], snapped, out[:, idx + 1 :]], dim=1)
        return out

    def geometry_loss(
        self,
        codepoint: torch.Tensor,
        font_meta: torch.Tensor,
        glyph: torch.Tensor,
        gt_geometry: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-label variance-normalised MSE in em units.

        ``gt_geometry`` is ``(B, 5)`` in em units.  Each label's squared error
        is divided by its dataset standard deviation (``self.geometry_std``) so a
        tiny label like descender depth is optimised as eagerly as scale_x /
        advance.  The prediction is *un*snapped here so the model trains on the
        continuous target (snapping is an inference-only post-process).

        ``weight`` optionally downweights noisy samples (``(B,)`` in ``[0, 1]``);
        the trainer passes an SNR-based weight so high-noise ``x0_pred`` steps do
        not corrupt the geometry head's gradient.
        """
        pred = self.predict_geometry(codepoint, font_meta, glyph, snap=False)
        se = (pred - gt_geometry) ** 2  # (B, 5)
        per_sample = (se / self.geometry_std.square()).mean(dim=1)  # (B,)
        if weight is not None:
            return (per_sample * weight).mean()
        return per_sample.mean()

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        codepoint: torch.Tensor,
        font_meta: torch.Tensor,
        x_self_cond: torch.Tensor | None = None,
        cond_drop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)
        c = self._cond(codepoint, font_meta, cond_drop=cond_drop)
        if self.cond_proj is not None:
            cond = self.cond_proj(torch.cat([t, c], dim=-1))
            t_emb, c_emb = None, cond
        else:
            t_emb, c_emb = t, c

        h = []
        for block1, block2, attn, downsample in self.downs:
            x = _checkpoint(block1, x, t_emb, c_emb)
            h.append(x)
            x = _checkpoint(block2, x, t_emb, c_emb)
            x = _checkpoint(attn, x)
            h.append(x)
            x = downsample(x)

        x = _checkpoint(self.mid_block1, x, t_emb, c_emb)
        x = _checkpoint(self.mid_attn, x)
        x = _checkpoint(self.mid_block2, x, t_emb, c_emb)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = _checkpoint(block1, x, t_emb, c_emb)
            x = torch.cat((x, h.pop()), dim=1)
            x = _checkpoint(block2, x, t_emb, c_emb)
            x = _checkpoint(attn, x)
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = _checkpoint(self.final_res_block, x, t_emb, c_emb)
        return self.final_conv(x)


class FontIdDiffusion(nn.Module):
    """Standard DDPM/DDIM process threading ``(codepoint, font_id)`` to the UNet."""

    def __init__(
        self,
        model: FontIdConditionalUnet,
        *,
        image_size: int,
        timesteps: int = 1000,
        sampling_timesteps: int | None = 50,
        beta_schedule: str = "cosine",
        ddim_sampling_eta: float = 0.0,
        self_condition: bool = False,
        min_snr_gamma: float = 5.0,
        cond_drop_prob: float = 0.0,
        cond_scale: float = 1.0,
        rescaled_phi: float = 0.7,
    ) -> None:
        super().__init__()
        assert model.channels == model.out_dim
        self.model = model
        self.channels = model.channels
        self.image_size = image_size
        self.self_condition = self_condition
        self.min_snr_gamma = min_snr_gamma
        self.cond_drop_prob = cond_drop_prob
        self.cond_scale = cond_scale
        self.rescaled_phi = rescaled_phi

        if beta_schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"unknown beta schedule {beta_schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.num_timesteps = int(timesteps)
        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        self.ddim_sampling_eta = ddim_sampling_eta

        register_buffer = lambda name, val: self.register_buffer(
            name, val.to(torch.float32)
        )
        register_buffer("betas", betas)
        register_buffer("alphas_cumprod", alphas_cumprod)
        register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        register_buffer(
            "sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1)
        )

    @property
    def device(self):
        return self.betas.device

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def geometry_weight(self, t: torch.Tensor) -> torch.Tensor:
        """SNR-based weight for the x0-space geometry loss, ``(B,)`` in ``[0, 1]``.

        The geometry head trains on the denoiser's own ``x0_pred``, which is only
        a meaningful reconstruction at low noise levels; at high ``t`` it is a
        noisy blur (the ``sqrt(1/alpha_cumprod - 1)`` amplification).  Weighting
        by ``min(SNR, gamma) / gamma`` concentrates the geometry gradient on the
        steps where ``x0_pred`` is actually legible.
        """
        snr = self.alphas_cumprod[t] / (1.0 - self.alphas_cumprod[t])
        gamma = self.min_snr_gamma if (self.min_snr_gamma or 0) > 0 else GEOMETRY_SNR_GAMMA
        return snr.clamp(max=gamma) / gamma

    def p_losses(self, x_start, t, codepoint, font_meta, noise=None):
        """Return just the diffusion loss (convenience over :meth:`p_losses_with_x0`)."""
        return self.p_losses_with_x0(x_start, t, codepoint, font_meta, noise)[0]

    def p_losses_with_x0(self, x_start, t, codepoint, font_meta, noise=None):
        """Return ``(diffusion_loss, predicted_x0)``.

        ``predicted_x0`` is the denoiser's own reconstruction of the glyph (in
        ``[0, 1]``, detached) — the glyph the model is actually producing at this
        noise level.  The geometry head trains on this (not the ground-truth
        glyph) so it sees the same distribution at training and sampling time.
        """
        noise = default(noise, lambda: torch.randn_like(x_start))
        x = self.q_sample(x_start, t, noise)

        # Classifier-free guidance dropout: the *same* mask is used for the
        # self-conditioning estimate and the main pass, so the denoiser never
        # mixes a conditional self-cond with an unconditional prediction.
        cond_drop = (
            torch.rand(x_start.shape[0], device=x_start.device) < self.cond_drop_prob
        )

        # Self-conditioning: ~50% of the time run a first pass under no_grad to
        # estimate x0, then feed it back as a conditioning channel.  This slows
        # training ~25% but improves sample quality.
        x_self_cond = None
        if self.self_condition and random() < 0.5:
            with torch.no_grad():
                first_pred = self.model(x, t, codepoint, font_meta, cond_drop=cond_drop)
                x_self_cond = (
                    self.predict_start_from_noise(x, t, first_pred)
                    .clamp(-1.0, 1.0)
                    .detach()
                )

        pred = self.model(
            x, t, codepoint, font_meta, x_self_cond=x_self_cond, cond_drop=cond_drop
        )
        x0_pred = self.predict_start_from_noise(x, t, pred).detach()

        if self.min_snr_gamma is None or self.min_snr_gamma <= 0:
            loss = F.mse_loss(pred, noise)
        else:
            # Min-SNR weighting for the noise (eps) prediction objective:
            #   w(t) = min(SNR(t), gamma) / SNR(t) = min(gamma / SNR(t), 1)
            # (raw min(SNR, gamma) is the signal/x0-prediction weight; the noise
            # objective divides by SNR).  This downweights the high-SNR
            # (low-noise) steps, whose noise-prediction gradient is
            # ill-conditioned.
            loss = F.mse_loss(pred, noise, reduction="none")
            loss = loss.mean(dim=(1, 2, 3))  # (B,) per-sample MSE
            snr = self.alphas_cumprod[t] / (1.0 - self.alphas_cumprod[t])  # (B,)
            weight = snr.clamp(max=self.min_snr_gamma) / snr
            loss = (loss * weight).mean()

        return loss, unnormalize_to_zero_to_one(x0_pred).clamp(0.0, 1.0), t

    def forward(self, img, codepoint, font_meta, times=None):
        return self.forward_with_x0(img, codepoint, font_meta, times)[0]

    def forward_with_x0(self, img, codepoint, font_meta, times=None):
        b = img.shape[0]
        img = normalize_to_neg_one_to_one(img)
        times = default(
            times,
            lambda: torch.randint(
                0, self.num_timesteps, (b,), device=img.device
            ).long(),
        )
        return self.p_losses_with_x0(img, times, codepoint, font_meta)

    @torch.no_grad()
    def sample(self, codepoint, font_meta):
        b = codepoint.shape[0]
        shape = (b, self.channels, self.image_size, self.image_size)
        return self.ddim_sample(codepoint, font_meta, shape)

    @torch.no_grad()
    def ddim_sample(self, codepoint, font_meta, shape):
        b = shape[0]
        device = self.device
        total = self.num_timesteps
        steps = min(self.sampling_timesteps, total)
        eta = self.ddim_sampling_eta

        times = torch.linspace(-1, total - 1, steps=steps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        img = torch.randn(shape, device=device)
        x_start = None
        for time, time_next in time_pairs:
            time_cond = torch.full((b,), time, device=device, dtype=torch.long)
            if self.cond_scale != 1.0:
                # Batch cond + uncond into one 2*B forward (halves kernel-launch
                # overhead vs two B-batch passes).  The unconditional half gets a
                # zero self-cond and the null conditioning, matching training.
                x_self_cond2 = (
                    None
                    if x_start is None
                    else torch.cat([x_start, x_start], dim=0)
                )
                out = self.model(
                    torch.cat([img, img], dim=0),
                    torch.cat([time_cond, time_cond], dim=0),
                    torch.cat([codepoint, codepoint], dim=0),
                    torch.cat([font_meta, font_meta], dim=0),
                    x_self_cond=x_self_cond2,
                    cond_drop=torch.cat(
                        [
                            torch.zeros(b, dtype=torch.bool, device=device),
                            torch.ones(b, dtype=torch.bool, device=device),
                        ],
                        dim=0,
                    ),
                ).float()
                cond, uncond = out.chunk(2, dim=0)
                scaled = uncond + self.cond_scale * (cond - uncond)
                if self.rescaled_phi and self.rescaled_phi > 0:
                    std = lambda t: torch.std(
                        t, dim=tuple(range(1, t.ndim)), keepdim=True
                    )
                    rescaled = scaled * (std(cond) / std(scaled).clamp_min(1e-6))
                    scaled = rescaled * self.rescaled_phi + scaled * (
                        1.0 - self.rescaled_phi
                    )
                pred_noise = scaled
            else:
                pred_noise = self.model(
                    img, time_cond, codepoint, font_meta, x_self_cond=x_start
                ).float()
            x_start = self.predict_start_from_noise(img, time_cond, pred_noise)
            x_start = x_start.clamp(-1.0, 1.0)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = (
                eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            )
            c = (1 - alpha_next - sigma**2).sqrt()
            noise = torch.randn_like(img)
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        return unnormalize_to_zero_to_one(img)


class FontIdDiffusionModel(SaveLoadModel):
    """Facade for the factorized (codepoint, font-ID) diffusion model."""

    def __init__(self, config: FontIdDiffusionConfig) -> None:
        super().__init__()
        if config.num_codepoints <= 0 or config.num_families <= 0:
            raise ValueError(
                "FontIdDiffusionConfig requires num_codepoints and num_families."
            )
        self.config = config

        unet = FontIdConditionalUnet(
            dim=config.dim,
            num_codepoints=config.num_codepoints,
            num_families=config.num_families,
            num_style_buckets=config.num_style_buckets,
            image_size=config.image_size,
            dim_mults=config.dim_mults,
            channels=config.channels,
            attn_dim_head=config.attn_dim_head,
            style_emb_dim=config.style_emb_dim,
            self_condition=config.self_condition,
            geometry_std=config.geometry_std,
            cond_mlp_hidden=config.cond_mlp_hidden,
        )
        self.diffusion = FontIdDiffusion(
            unet,
            image_size=config.image_size,
            timesteps=config.timesteps,
            sampling_timesteps=config.sampling_timesteps,
            beta_schedule=config.beta_schedule,
            ddim_sampling_eta=config.ddim_sampling_eta,
            self_condition=config.self_condition,
            min_snr_gamma=config.min_snr_gamma,
            cond_drop_prob=config.cond_drop_prob,
            cond_scale=config.cond_scale,
            rescaled_phi=config.rescaled_phi,
        )

    def forward(
        self, img: torch.Tensor, codepoint: torch.Tensor, font_meta: torch.Tensor
    ) -> torch.Tensor:
        return self.diffusion(img, codepoint, font_meta)

    def forward_with_x0(
        self, img: torch.Tensor, codepoint: torch.Tensor, font_meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(diffusion_loss, predicted_x0, t)`` for one training batch.

        ``predicted_x0`` is the denoiser's own reconstruction (in ``[0, 1]``,
        detached) and is the input the geometry head should train on.  ``t`` is
        the sampled timestep, used to SNR-weight the geometry loss.
        """
        return self.diffusion.forward_with_x0(img, codepoint, font_meta)

    @torch.no_grad()
    def sample(self, codepoint: torch.Tensor, font_meta: torch.Tensor) -> torch.Tensor:
        return self.diffusion.sample(codepoint, font_meta)

    def predict_geometry(
        self,
        codepoint: torch.Tensor,
        font_meta: torch.Tensor,
        glyph: torch.Tensor,
        snap: bool = True,
    ) -> torch.Tensor:
        """Predict the five geometry labels (em units) for ``glyph``."""
        return self.diffusion.model.predict_geometry(
            codepoint, font_meta, glyph, snap=snap
        )

    def geometry_loss(
        self,
        codepoint: torch.Tensor,
        font_meta: torch.Tensor,
        glyph: torch.Tensor,
        gt_geometry: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-value MSE in em units between predicted and target geometry labels."""
        return self.diffusion.model.geometry_loss(
            codepoint, font_meta, glyph, gt_geometry, weight=weight
        )


def build_fontid_model(config: FontIdDiffusionConfig) -> FontIdDiffusionModel:
    """Construct a ``FontIdDiffusionModel`` from a config."""
    return FontIdDiffusionModel(config)
