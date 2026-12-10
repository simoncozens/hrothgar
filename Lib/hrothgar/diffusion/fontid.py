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

from glyphloss import GlyphReconstructionLoss

from hrothgar.diffusion.attention import SDPAAttention
from hrothgar.diffusion.config import FontIdDiffusionConfig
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
        cond_mlp_hidden: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.out_dim = channels
        self.self_condition = self_condition
        self.attn_dim_head = attn_dim_head
        self.dropout = nn.Dropout(dropout)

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
            if x.shape[-1] <= 32:
                x = self.dropout(x)
            x = _checkpoint(attn, x)
            h.append(x)
            x = downsample(x)

        x = _checkpoint(self.mid_block1, x, t_emb, c_emb)
        x = _checkpoint(self.mid_attn, x)
        x = _checkpoint(self.mid_block2, x, t_emb, c_emb)
        if x.shape[-1] <= 32:
            x = self.dropout(x)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = _checkpoint(block1, x, t_emb, c_emb)
            x = torch.cat((x, h.pop()), dim=1)
            x = _checkpoint(block2, x, t_emb, c_emb)
            if x.shape[-1] <= 32:
                x = self.dropout(x)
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
        min_snr_gamma: float = 0.0,
        cond_drop_prob: float = 0.0,
        cond_scale: float = 1.0,
        rescaled_phi: float = 0.0,
        glyphloss_weight: float = 0.0,
        glyphloss_snr_gate: float = 1.0,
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
        self.glyphloss_weight = glyphloss_weight
        self.glyphloss_snr_gate = glyphloss_snr_gate
        self.glyphloss_fn = GlyphReconstructionLoss()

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

    def predict_noise_from_start(self, x_t, t, x0):
        """Inverse of :meth:`predict_start_from_noise`: recover the added noise.

        ``eps = (x_t - √ᾱ · x0) / √(1−ᾱ)``.  Only called during sampling (after
        a rescale in x0 space), so the denominator is well away from zero at the
        timesteps the DDIM loop visits.
        """
        return (
            x_t - extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x0
        ) / extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape).clamp_min(1e-6)

    def p_losses(self, x_start, t, codepoint, font_meta, noise=None):
        """Return the diffusion loss for one training batch."""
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

        # Auxiliary edge-weighted glyph reconstruction loss on the predicted x0,
        # gated to low-noise timesteps where x0_pred is legible.  This pushes
        # gradient toward the anti-aliased outline instead of the flat
        # black/white interior, so the model spends capacity on edge detail
        # rather than on making ink black and paper white.
        if self.glyphloss_weight > 0:
            snr = self.alphas_cumprod[t] / (1.0 - self.alphas_cumprod[t])  # (B,)
            gate = snr > self.glyphloss_snr_gate
            if gate.any():
                # glyphloss's FFT spectral term needs fp32, so run it outside the
                # bf16 autocast region; the explicit casts keep the gradient path
                # back to ``pred``.
                with torch.autocast(device_type="cuda", enabled=False):
                    x0_pred = self.predict_start_from_noise(
                        x[gate].float(), t[gate], pred[gate].float()
                    ).clamp(-1.0, 1.0)
                    pred_01 = unnormalize_to_zero_to_one(x0_pred)
                    tgt_01 = unnormalize_to_zero_to_one(x_start[gate].float())
                    glyph = self.glyphloss_fn(pred_01, tgt_01)
                loss = loss + self.glyphloss_weight * glyph

        return loss

    def p_losses_unweighted(self, x_start, t, codepoint, font_meta, noise):
        """Unweighted per-sample epsilon MSE at fixed ``(t, noise)``.

        A deterministic function of the weights: full conditioning (no CFG
        dropout) and no self-conditioning.  Used by the timestep-banded held-out
        diagnostic; unlike :meth:`p_losses` it applies no min-SNR weighting, so
        each band's value is not crushed toward zero at low noise and is
        directly comparable across ``--min-snr-gamma`` settings.  ``x_start``
        must already be in ``[-1, 1]``.
        """
        x = self.q_sample(x_start, t, noise)
        pred = self.model(x, t, codepoint, font_meta, x_self_cond=None, cond_drop=None)
        return F.mse_loss(pred, noise, reduction="none").mean(dim=(1, 2, 3))

    def forward(self, img, codepoint, font_meta, times=None):
        b = img.shape[0]
        img = normalize_to_neg_one_to_one(img)
        times = default(
            times,
            lambda: torch.randint(
                0, self.num_timesteps, (b,), device=img.device
            ).long(),
        )
        return self.p_losses(img, times, codepoint, font_meta)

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
        # Track the conditional and unconditional x0 estimates separately, so
        # each half of the CFG forward is self-conditioned on its *own*
        # previous-step x0 — matching training, where the unconditional pass
        # never sees a sharp conditional x0.
        x_start_cond = None
        x_start_uncond = None
        for time, time_next in time_pairs:
            time_cond = torch.full((b,), time, device=device, dtype=torch.long)
            if self.cond_scale != 1.0:
                # Batch cond + uncond into one 2*B forward (halves kernel-launch
                # overhead vs two B-batch passes).  Each half gets its own
                # previous-step x0 as self-conditioning.
                x_self_cond2 = (
                    None
                    if x_start_cond is None
                    else torch.cat([x_start_cond, x_start_uncond], dim=0)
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

                # Keep unclamped conditional x0 for CFG rescaling so both stds
                # are measured on the same unclamped footing, and clamped x0s
                # for each branch's next-step self-conditioning.
                x_start_cond_raw = self.predict_start_from_noise(
                    img, time_cond, cond
                )
                x_start_cond = x_start_cond_raw.clamp(-1.0, 1.0)
                x_start_uncond = self.predict_start_from_noise(
                    img, time_cond, uncond
                ).clamp(-1.0, 1.0)

                scaled = uncond + self.cond_scale * (cond - uncond)
                x_start = self.predict_start_from_noise(img, time_cond, scaled)
                if self.rescaled_phi and self.rescaled_phi > 0:
                    # Rescale in unclamped x0 space around each image's mean so
                    # both stds are comparable (unclamped vs unclamped) and the
                    # near-white background is not pulled toward mid-grey (0).
                    dims = tuple(range(1, x_start.ndim))
                    std_cond = torch.std(x_start_cond_raw, dim=dims, keepdim=True)
                    std_cfg = torch.std(x_start, dim=dims, keepdim=True).clamp_min(1e-6)
                    mean_cfg = x_start.mean(dim=dims, keepdim=True)
                    rescaled = mean_cfg + (x_start - mean_cfg) * (std_cond / std_cfg)
                    x_start = rescaled * self.rescaled_phi + x_start * (
                        1.0 - self.rescaled_phi
                    )
                x_start = x_start.clamp(-1.0, 1.0)
            else:
                pred_noise = self.model(
                    img, time_cond, codepoint, font_meta, x_self_cond=x_start_cond
                ).float()
                x_start = self.predict_start_from_noise(
                    img, time_cond, pred_noise
                ).clamp(-1.0, 1.0)
                x_start_cond = x_start

            if time_next < 0:
                img = x_start
                continue

            # Derive epsilon from the final clamped x_start so the DDIM update
            # uses a mutually consistent (x_start, pred_noise) pair regardless
            # of whether CFG, rescaling, or clamping modified x_start.
            pred_noise = self.predict_noise_from_start(img, time_cond, x_start)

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
            cond_mlp_hidden=config.cond_mlp_hidden,
            dropout=config.dropout,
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
            glyphloss_weight=config.glyphloss_weight,
            glyphloss_snr_gate=config.glyphloss_snr_gate,
        )

    def forward(
        self, img: torch.Tensor, codepoint: torch.Tensor, font_meta: torch.Tensor
    ) -> torch.Tensor:
        return self.diffusion(img, codepoint, font_meta)

    def p_losses_unweighted(
        self,
        img: torch.Tensor,
        codepoint: torch.Tensor,
        font_meta: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Unweighted per-sample epsilon MSE for ``img`` at fixed ``(t, noise)``.

        ``img`` is in ``[0, 1]``; it is normalized to ``[-1, 1]`` before the
        forward pass.  Full conditioning, no self-conditioning, no min-SNR
        weighting — the deterministic single-step denoising error.
        """
        img = normalize_to_neg_one_to_one(img)
        return self.diffusion.p_losses_unweighted(img, t, codepoint, font_meta, noise)

    @torch.no_grad()
    def sample(self, codepoint: torch.Tensor, font_meta: torch.Tensor) -> torch.Tensor:
        return self.diffusion.sample(codepoint, font_meta)


def build_fontid_model(config: FontIdDiffusionConfig) -> FontIdDiffusionModel:
    """Construct a ``FontIdDiffusionModel`` from a config."""
    return FontIdDiffusionModel(config)
