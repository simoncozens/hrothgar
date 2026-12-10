"""Configuration for the diffusion glyph generator.

Phase 1 is a **class-conditional** diffusion model: each training sample is a
``(glyph image, class id)`` pair, where the class id folds codepoint and style
axis position into a single label.  This is the fastest path to answer "is
diffusion even capable of rendering fine style detail", before we invest in the
exemplar-conditional UNet + cross-attention of Phase 2 (the many-shot mode that
maps onto our actual pain points).

The heavy lifting is delegated to ``denoising_diffusion_pytorch``'s
classifier-free-guidance module, which already provides a class-conditional
``Unet`` and a ``GaussianDiffusion`` that threads ``classes`` through training
and sampling.  We only configure it; we do not reimplement the diffusion
process.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path


# SNR cap for the x0-space geometry loss.  The geometry head trains on the
# denoiser's predicted x0, which is only legible at low noise levels; weighting
# the loss by ``min(SNR, gamma) / gamma`` concentrates its gradient there.
GEOMETRY_SNR_GAMMA = 5.0


@dataclass
class DiffusionConfig:
    """Configuration for the class-conditional diffusion glyph generator."""

    # Rendering / I/O.
    image_size: int = 128
    channels: int = 1  # grayscale

    # Class vocabulary size.  This is data-derived (codepoint set x axis
    # positions), not a hyperparameter; set it from the dataset before building
    # the model.
    num_classes: int = 0

    # UNet.
    dim: int = 64
    dim_mults: tuple[int, ...] = (1, 2, 4, 8)
    attn_dim_head: int = 32
    attn_heads: int = 4

    # Diffusion process.
    timesteps: int = 250
    # Number of reverse steps used at sampling time.  ``None`` means "full
    # reverse" (``timesteps`` steps).  Smaller values switch the library into
    # DDIM sampling and are much faster for the canary's frequent eval.
    sampling_timesteps: int | None = 50
    objective: str = "pred_noise"
    beta_schedule: str = "cosine"
    ddim_sampling_eta: float = 0.0  # 0 = deterministic DDIM

    # Classifier-free guidance.  ``cond_drop_prob`` is the fraction of training
    # samples whose class embedding is replaced with the learned null embedding;
    # ``cond_scale`` is the guidance scale used at sampling time.  The library
    # samples via ``forward_with_cond_scale``, which unpacks a two-tuple only
    # when ``cond_scale != 1``, so keep ``cond_scale != 1.0``.
    cond_drop_prob: float = 0.1
    cond_scale: float = 3.0

    # Training.
    learning_rate: float = 1e-4
    weight_decay: float = 0.0

    # Auxiliary reconstruction objective.  ``glyphloss_weight`` adds a
    # curvature-weighted glyph reconstruction loss on a *sampled* glyph
    # (differentiable DDIM sampling from pure noise), so the gradient reaches
    # the class conditioning — the thing a single-timestep ``x_0`` recovery
    # cannot do.  ``0`` disables it (pure diffusion).
    glyphloss_weight: float = 0.0
    # Number of DDIM steps in the differentiable sample (smaller = cheaper but
    # coarser).  Sampling from pure noise is what forces the conditioning to
    # carry fine detail.
    glyphloss_sample_steps: int = 10
    # Compute the auxiliary loss every N training steps.  Backprop through the
    # sample chain is expensive, so it is amortized across steps.
    glyphloss_sample_every: int = 20

    def save_sidecar(self, model_path) -> None:
        """Save config as a JSON sidecar alongside the model weights."""
        import hrothgar.utils as u

        config_path = Path(str(model_path)).with_suffix(".conf.json")
        data = dataclasses.asdict(self)
        data["git_sha"] = u.git_short_sha()
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")

    @classmethod
    def from_sidecar(cls, model_path):
        """Load config from a JSON sidecar alongside the model weights."""
        config_path = Path(str(model_path)).with_suffix(".conf.json")
        if not config_path.exists():
            raise FileNotFoundError(f"Config sidecar not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class DiffusionLossWeights:
    """Weights for the auxiliary losses reported on sampled glyphs.

    The diffusion *training* objective is the noise-prediction MSE produced by
    ``GaussianDiffusion.forward``; these weights belong to the canary's
    optional supervision signals (L1 / LPIPS / glyphloss / axis regression) on
    the sampled output.  They default to 0 so Phase 1 starts as pure diffusion.
    """

    l1: float = 0.0
    lpips: float = 0.0
    glyphloss: float = 0.0
    axis: float = 0.0


@dataclass
class ExemplarDiffusionConfig:
    """Configuration for the Phase 2 exemplar-conditional diffusion model.

    The denoiser is conditioned on (a) a *flat per-font style vector* — a set
    of evidence glyphs encoded by a shared CNN and globally pooled — and (b) the
    *target codepoint* as a learned embedding.  The style vector comes from a
    **per-font memory bank** (one learned vector per font instance) that is
    warm-started from the evidence encoder, trained by the diffusion gradient,
    and held near the encoder by a coupling loss (see ``exemplar.py``).
    """

    image_size: int = 128
    channels: int = 1

    # Vocabulary sizes (data-derived; set before building the model).
    num_codepoints: int = 0
    num_instances: int = 0

    # Style encoder: evidence glyphs -> (context_dim,) flat style vector.  The
    # encoder downsamples through a ``style_out_res`` grid before globally
    # pooling, so it still has spatial structure to detect features (a serif
    # *here*) before summarising into a placement-invariant vector.
    context_dim: int = 256
    style_out_res: int = 8
    style_encoder_base_channels: int = 64
    num_evidence_glyphs: int = 8
    # Weight of the memory→encoder coupling loss (``‖memory[f] − encoder(e)‖²``,
    # memory detached): trains the encoder to mimic the memory without dragging
    # the memory toward the shared encoder (which would re-introduce stylistic
    # collapse).
    memory_coupling_weight: float = 0.1

    # Denoiser UNet.
    dim: int = 64
    dim_mults: tuple[int, ...] = (1, 2, 4, 8)
    # SDPA attention head width; heads scale as dim // attn_dim_head (full width).
    attn_dim_head: int = 32
    # Feature-map resolutions (side length) where self-attention runs.  At
    # image_size=128 with dim_mults=(1,2,4,8) the stage resolutions are
    # 128, 64, 32, 16, so 8 never occurs; keep only the resolutions that exist.
    attn_resolutions: tuple[int, ...] = (16, 32)
    # Width of the shared conditioning projection.  When set (> 0), the full
    # (time, class) conditioning is folded into this many dims once and each
    # ResnetBlock's FiLM becomes a small expansion from it; None/0 = the default
    # per-block ``Linear(time+class -> 2*dim_out)``.
    cond_mlp_hidden: int | None = None

    # Diffusion process.
    timesteps: int = 250
    sampling_timesteps: int | None = 50
    beta_schedule: str = "cosine"
    ddim_sampling_eta: float = 0.0
    # Self-conditioning + min-SNR weighting, matching the fontid model.
    self_condition: bool = True
    min_snr_gamma: float = 5.0
    # Classifier-free guidance.  ``cond_drop_prob`` is the fraction of training
    # samples whose (codepoint, style) conditioning is replaced with a learned
    # null embedding; ``cond_scale`` is the guidance scale used at sampling.
    # ``rescaled_phi`` interpolates the CFG output toward a std-preserving
    # rescaling so guidance sharpens without over-saturating near-binary ink.
    cond_drop_prob: float = 0.1
    cond_scale: float = 2.0
    rescaled_phi: float = 0.7

    # Training.
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 2000
    # Geometry regression (em-unit labels), mirroring the fontid head.
    geometry_loss_weight: float = 1.0
    geometry_std: tuple[float, ...] | None = None

    def save_sidecar(self, model_path, extra: dict | None = None) -> None:
        """Save config as a JSON sidecar alongside the model weights.

        ``extra`` holds additional keys to persist alongside the config fields
        (the training loop passes the full command-line arguments here) so a
        resumed run can reproduce its original hyperparameters.
        """
        import hrothgar.utils as u

        config_path = Path(str(model_path)).with_suffix(".conf.json")
        data = dataclasses.asdict(self)
        data["git_sha"] = u.git_short_sha()
        if extra:
            data.update(extra)
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")

    @classmethod
    def from_sidecar(cls, model_path):
        """Load config from a JSON sidecar alongside the model weights."""
        config_path = Path(str(model_path)).with_suffix(".conf.json")
        if not config_path.exists():
            raise FileNotFoundError(f"Config sidecar not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class FontIdDiffusionConfig:
    """Configuration for the factorized (codepoint, font-ID) diffusion model.

    VecFusion's "incomplete fonts" recipe: one-hot codepoint -> embedding ``g``
    and one-hot font style -> embedding ``f``, both injected into the denoiser's
    time embedding.  No exemplar images, no cross-attention — the font's style
    is learned during training from its other glyphs and compressed into the
    font embedding.  Suitable only for *in-corpus* fonts (fill-in-the-library),
    not novel-font generalization.
    """

    image_size: int = 128
    channels: int = 1

    # Vocabulary sizes (data-derived; set before building the model).
    num_codepoints: int = 0
    num_families: int = 0
    # Style is upright vs italic (a one-hot).  There is no weight conditioning:
    # masters are generated at Regular only and adjusted post-hoc in vector
    # space.
    num_style_buckets: int = 2

    # Denoiser UNet.
    dim: int = 128
    dim_mults: tuple[int, ...] = (1, 2, 4, 8)
    # SDPA attention head width; heads scale as dim // attn_dim_head (full width).
    attn_dim_head: int = 32
    # Width of the style conditioning embeddings (family / style bucket / italic
    # residual).  Decoupled from ``dim`` (and therefore from the time embedding
    # width ``dim * 4``) so style capacity can be tuned independently of the
    # denoiser width.  Defaults to 2x the content (codepoint) embedding, which
    # stays at ``dim * 4``.
    style_emb_dim: int = 1024
    # Width of the shared conditioning projection.  When set (> 0), the full
    # (time, class) conditioning is folded into this many dims once and each
    # ResnetBlock's FiLM becomes a small expansion from it; None/0 = the default
    # per-block ``Linear(time+class -> 2*dim_out)``.
    cond_mlp_hidden: int | None = None
    # Dropout applied between UNet residual blocks (feature regularization).
    # Disabled at inference automatically: the EMA shadow runs in eval mode.
    dropout: float = 0.1

    # Diffusion process.
    timesteps: int = 1000
    sampling_timesteps: int | None = 50
    beta_schedule: str = "cosine"
    ddim_sampling_eta: float = 0.0
    # Min-SNR loss weighting (for the noise/eps objective):
    # w(t) = min(SNR(t), gamma) / SNR(t) = min(gamma / SNR(t), 1).  ``<= 0``
    # disables it (uniform weighting — default, because min-SNR on eps + cosine
    # heavily downweights low-t steps where stroke edges and serifs converge).
    min_snr_gamma: float = 0.0
    # Self-conditioning: condition the denoiser on its own predicted x0 from the
    # previous sampling step (and ~50% of the time during training).
    self_condition: bool = True
    # Classifier-free guidance.  ``cond_drop_prob`` is the fraction of training
    # samples whose (codepoint, style) conditioning is replaced with a learned
    # null embedding; ``cond_scale`` is the guidance scale used at sampling.
    # ``rescaled_phi`` interpolates the CFG x0 prediction toward a std-preserving
    # rescaling; 0.0 (disabled) is the default for near-binary glyphs at
    # moderate cond_scale, where clamping x0 to [-1, 1] is sufficient.
    cond_drop_prob: float = 0.1
    cond_scale: float = 2.0
    rescaled_phi: float = 0.0

    # Training.
    learning_rate: float = 3.24e-5
    weight_decay: float = 0.01
    # Linear LR warmup (steps), then cosine decay to ``learning_rate *
    # lr_min_ratio`` over the remainder of the training horizon.
    warmup_steps: int = 2000
    # Cosine-decay floor as a fraction of ``learning_rate`` (0 = anneal to 0).
    lr_min_ratio: float = 0.0
    # Auxiliary edge-weighted glyph reconstruction loss (glyphloss) on the
    # predicted x0, gated to low-noise timesteps where x0_pred is legible.
    # 0 disables it (pure diffusion).
    glyphloss_weight: float = 0.0
    # Apply glyphloss only where SNR = ᾱ/(1−ᾱ) exceeds this (low-noise steps).
    glyphloss_snr_gate: float = 1.0

    def save_sidecar(self, model_path, extra: dict | None = None) -> None:
        """Save config as a JSON sidecar alongside the model weights.

        ``extra`` holds additional keys to persist alongside the config fields
        (the training loop passes the full command-line arguments here) so a
        resumed run can reproduce its original hyperparameters.
        """
        import hrothgar.utils as u

        config_path = Path(str(model_path)).with_suffix(".conf.json")
        data = dataclasses.asdict(self)
        data["git_sha"] = u.git_short_sha()
        if extra:
            data.update(extra)
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")

    @classmethod
    def from_sidecar(cls, model_path):
        """Load config from a JSON sidecar alongside the model weights."""
        config_path = Path(str(model_path)).with_suffix(".conf.json")
        if not config_path.exists():
            raise FileNotFoundError(f"Config sidecar not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
