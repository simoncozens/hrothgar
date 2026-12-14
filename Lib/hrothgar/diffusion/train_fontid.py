"""Training loop for the factorized (codepoint, font-ID) diffusion model.

The real thing: a full Google Fonts dataset with a codepoint-based train/val
split (hold out ``(font, codepoint)`` pairs), training the VecFusion
"incomplete fonts" recipe and validating on the held-out pairs.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torchmetrics.image import StructuralSimilarityIndexMeasure

from hrothgar.diffusion.config import FontIdDiffusionConfig
from hrothgar.diffusion.dataset_fontid import FontIdDatasetMaker
from hrothgar.diffusion.fontid import build_fontid_model
from hrothgar.generation_critic.skeleton import (
    SKELETON_HAUSDORFF_THRESHOLD,
    hausdorff_distance,
)
from hrothgar.render import render
from hrothgar.utils import (
    EMA,
    EMA_DECAY,
    TrainingLoop,
    apply_cli_defaults,
    load_cli_defaults,
    optimizer_param_groups,
)


# --- validation-metric helpers -------------------------------------------

# Ink is dark (near 0) on white (near 1); this is the shared threshold in
# hrothgar.render, halving the [0, 1] coverage range.
_INK_THRESHOLD = 0.5
# torchmetrics SSIM convolves an 11x11 Gaussian window, so a crop smaller than
# this must be padded (with paper) before it can be scored.
_SSIM_WINDOW = 11

# Timestep-banded held-out denoising loss.  Three fixed timesteps per band (as
# fractions of ``num_timesteps``), so each band is a 3-point mean.  The split is
# in *noise level*, not raw t index, because the cosine schedule is non-uniform
# in t.  high_t ~ coarse structure (the overfitting canary), mid_t ~ contour,
# low_t ~ fine detail (which has a non-zero floor).
VAL_LOSS_BANDS = {
    "high_t": (0.85, 0.92, 0.99),
    "mid_t": (0.4, 0.5, 0.6),
    "low_t": (0.02, 0.1, 0.2),
}
# Number of held-out glyphs the diagnostic evaluates (fixed, deterministic).
VAL_LOSS_N = 256
# Seed for the fixed per-timestep noise; deterministic across calls and runs.
VAL_LOSS_SEED = 0


def _ink_mask(img: torch.Tensor) -> torch.Tensor:
    """Ink pixels of a ``(H, W)`` image in ``[0, 1]`` (dark = ink)."""
    return img < _INK_THRESHOLD


def _tight_bbox(mask: torch.Tensor) -> tuple[int, int, int, int] | None:
    """Tight ``(y0, x0, y1, x1)`` of the ``True`` pixels, or ``None`` if empty."""
    rows = mask.any(dim=1)
    cols = mask.any(dim=0)
    if not rows.any():
        return None
    ys = rows.nonzero().flatten()
    xs = cols.nonzero().flatten()
    return (int(ys[0]), int(xs[0]), int(ys[-1]) + 1, int(xs[-1]) + 1)


def _bbox_iou(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> float:
    """IoU of two ``(y0, x0, y1, x1)`` boxes; ``None`` (empty) scores 0."""
    if a is None or b is None:
        return 0.0
    y0, x0 = max(a[0], b[0]), max(a[1], b[1])
    y1, x1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _shape_metrics(
    rec: torch.Tensor,
    gt: torch.Tensor,
    gt_mask: torch.Tensor,
    ssim,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(L1, SSIM)`` of ``rec`` vs ``gt`` inside the GT ink region only.

    Crops both to the GT ink bbox at native resolution (no stretch), so layout
    — position, size, aspect — stays in :func:`_bbox_iou` and only the ink's
    internal structure is scored here.  Background agreement therefore cannot
    inflate the number.  A blank GT (no ink) degenerates to the full frame.
    """
    bbox = _tight_bbox(gt_mask)
    if bbox is None:
        return F.l1_loss(rec, gt), ssim(rec[None, None], gt[None, None])
    y0, x0, y1, x1 = bbox
    rec = rec[y0:y1, x0:x1]
    gt = gt[y0:y1, x0:x1]
    h, w = rec.shape
    ph, pw = max(0, _SSIM_WINDOW - h), max(0, _SSIM_WINDOW - w)
    if ph or pw:
        # Pad with paper so the crop meets torchmetrics' 11x11 window floor.
        rec = F.pad(rec, (0, pw, 0, ph), value=1.0)
        gt = F.pad(gt, (0, pw, 0, ph), value=1.0)
    return F.l1_loss(rec, gt), ssim(rec[None, None], gt[None, None])


# Critic verdict -> ink colour (RGB, 0..1) for the validation visualization.
# dark green = clean (passed all critics); dark red = failed (the specific
# critics that fired are spelled out in a white-on-red corner label).
CRITIC_COLORS = {
    "clean": (0.0, 0.45, 0.0),
    "fail": (0.7, 0.0, 0.0),
}


def _tint_glyphs(glyphs: torch.Tensor, colors: torch.Tensor) -> torch.Tensor:
    """Tint the ink of ``(N, 1, H, W)`` [0,1] ink=0 glyphs to ``(N, 3)`` RGB colors.

    Background stays white (1.0); the ink (near 0) takes the colour.
    """
    ink = 1.0 - glyphs
    return 1.0 - ink * (1.0 - colors[:, :, None, None])


def _draw_critic_labels(glyphs: torch.Tensor, labels: list[str]) -> torch.Tensor:
    """Compose a white-on-red critic label into the bottom-right of each glyph.

    ``glyphs`` is ``(N, 3, H, W)`` float32 in ``[0, 1]``; ``labels`` is a
    length-``N`` list of strings (``""`` = clean, no label).  ``"CSK"`` means
    content + style + skeleton all fired.  Returns a new tensor.
    """
    out: list[torch.Tensor] = []
    for img, lab in zip(glyphs, labels):
        if not lab:
            out.append(img.detach().cpu())
            continue
        arr = (img.detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype("uint8")
        pil = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(pil)
        W, H = pil.size
        fh = max(9, H // 5)
        font = ImageFont.load_default(size=fh)
        tw = max(int(len(lab) * fh * 0.62), 8)
        box = (W - tw - 4, H - fh - 4, W - 2, H - 2)
        draw.rectangle(box, fill=(205, 0, 0))
        draw.text((box[0] + 2, box[1] - 1), lab, fill=(255, 255, 255), font=font)
        out.append(
            torch.from_numpy(np.asarray(pil).astype("float32") / 255.0).permute(2, 0, 1)
        )
    return torch.stack(out).to(glyphs.device)


class FontIdTrainingLoop(TrainingLoop):
    """Factorized font-ID diffusion training loop."""

    def post_init(self, train_args) -> None:
        maker = FontIdDatasetMaker(
            train_args.dataset_path,
            batch_size=train_args.batch_size,
            image_size=train_args.image_size,
            character_set=train_args.character_set,
            extra_codepoints=train_args.extra_codepoints,
            remove_codepoints=train_args.remove_codepoints,
            oversample_codepoints=train_args.oversample_codepoints,
            num_instances=train_args.num_instances,
            strata=train_args.subset_strata,
            instance_strategy=train_args.instance_strategy,
            max_per_unit=train_args.max_per_unit,
            avg_instances=train_args.avg_instances,
            target_frac=train_args.target_frac,
            prefer_multi_target=train_args.prefer_multi_target,
            replacement=train_args.replacement,
            subset_seed=train_args.subset_seed,
            heldout_fraction=train_args.heldout_fraction,
            min_train_fonts_per_codepoint=train_args.min_train_fonts_per_codepoint,
            split_seed=train_args.split_seed,
        )
        self.maker = maker

        # Generation critics (optional): log content/style/skeleton-error rates
        # at validation time if their banks have been built.  Loaded lazily so
        # training steps don't pay DINO's residency cost.
        self.critic = None
        self.critic_bank = None
        self.style_critic = None
        self.style_bank = None
        critic_arg = getattr(train_args, "critic_bank", None)
        if critic_arg and (Path(critic_arg) / "bank.npz").exists():
            self.critic_bank = Path(critic_arg)
        if critic_arg and (Path(critic_arg) / "style_bank.npz").exists():
            self.style_bank = Path(critic_arg)

        config = FontIdDiffusionConfig(
            image_size=train_args.image_size,
            num_codepoints=maker.num_codepoints,
            num_families=maker.num_families,
            num_style_buckets=maker.num_style_buckets,
            dim=train_args.dim,
            dim_mults=train_args.dim_mults,
            style_emb_dim=train_args.style_emb_dim,
            cond_mlp_hidden=train_args.cond_mlp_hidden,
            dropout=train_args.dropout,
            timesteps=train_args.timesteps,
            sampling_timesteps=train_args.sampling_timesteps,
            learning_rate=train_args.learning_rate,
            weight_decay=train_args.weight_decay,
            warmup_steps=train_args.warmup_steps,
            lr_min_ratio=train_args.lr_min_ratio,
            min_snr_gamma=train_args.min_snr_gamma,
            cond_drop_prob=train_args.cond_drop_prob,
            cond_scale=train_args.cond_scale,
            rescaled_phi=train_args.rescaled_phi,
            glyphloss_weight=train_args.glyphloss_weight,
            glyphloss_snr_gate=train_args.glyphloss_snr_gate,
        )
        config.save_sidecar(
            train_args.model_path,
            extra={"cli_args": getattr(train_args, "cli_args", {})},
        )
        # Persist the codepoint ordering so inference can map a codepoint to its id.
        with Path(str(train_args.model_path) + ".codepoints.json").open("w") as f:
            json.dump(maker.cp_list, f, indent=2)
            f.write("\n")
        # Persist per-instance identity and factorized conditioning
        # (family id, style) so inference can reconstruct the exact
        # training-time conditioning for every font file / variable location.
        with Path(str(train_args.model_path) + ".instances.json").open("w") as f:
            json.dump(maker.instance_sidecar(), f, indent=2)
            f.write("\n")

        self.model = build_fontid_model(config).to(self.device)
        self.ema = EMA(self.model, decay=EMA_DECAY)
        self.base_lr = train_args.learning_rate
        self.min_lr = train_args.learning_rate * train_args.lr_min_ratio
        self.warmup_steps = train_args.warmup_steps
        self.grad_clip_norm = train_args.grad_clip
        self.optimizer = torch.optim.AdamW(
            optimizer_param_groups(self.model, train_args.weight_decay),
            lr=train_args.learning_rate,
            fused=(self.device.type == "cuda"),
        )

        # Mixed precision.  bf16 needs no loss scaling (same exponent range as
        # fp32); the FFT-based glyphloss is not in this model's path, so bf16
        # is safe.
        self.use_amp = train_args.precision == "bf16"
        self.amp_dtype = torch.bfloat16 if self.use_amp else None
        if self.use_amp and self.device.type != "cuda":
            raise ValueError(
                f"precision={train_args.precision} requires CUDA, got {self.device}"
            )

        self.train_loader = maker.train_loader()
        self.val_loader = maker.val_loader()

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)

        # Timestep-banded held-out denoising loss: a cheap, low-variance
        # generalization read on its own cadence (see VAL_LOSS_BANDS).
        self.val_loss_every = train_args.val_loss_every
        self.num_timesteps = config.timesteps
        fixed = maker.fixed_val_batch(VAL_LOSS_N)
        self.val_loss_gt = fixed["images"]  # (N, 1, H, W) on CPU, in [0, 1]
        self.val_loss_cp = fixed["codepoints"]  # (N,)
        self.val_loss_fm = fixed["font_meta"]  # (N, 2)
        self.val_loss_timesteps = {
            band: [
                min(int(f * self.num_timesteps), self.num_timesteps - 1)
                for f in fracs
            ]
            for band, fracs in VAL_LOSS_BANDS.items()
        }

        self.target_steps = train_args.target_steps
        self.validation_every = train_args.validation_every
        self.validation_batches = train_args.validation_batches
        self.num_epochs = (
            (self.target_steps * self.grad_accum_steps)
            // max(len(self.train_loader), 1)
        ) + 1
        self.validation_direction = "higher"  # maximize held-out frame SSIM
        if self.grad_accum_steps > 1:
            print(
                f"Gradient accumulation: {self.grad_accum_steps} micro-batches x "
                f"{train_args.batch_size} = "
                f"{train_args.batch_size * self.grad_accum_steps} effective batch size"
            )

    def _autocast_context(self):
        if not self.use_amp:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _set_lr(self) -> float:
        """Linear warmup, then cosine decay to ``min_lr`` over the horizon.

        The cosine anneal is the defence against the late-stage memorization
        that shows up as ``bbox_iou`` peaking then diverging on held-out glyphs
        while train loss keeps falling.  ``global_step`` is restored on resume,
        so the schedule continues seamlessly from the resumed position.
        """
        step = self.global_step + 1
        if step < self.warmup_steps:
            lr = self.base_lr * (step / self.warmup_steps)
        else:
            horizon = max(self.target_steps - self.warmup_steps, 1)
            progress = min((step - self.warmup_steps) / horizon, 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _clip_gradients(self) -> None:
        if self.grad_clip_norm:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

    def train_step(self, batch):
        self._set_lr()
        images = batch["images"].to(self.device)
        codepoints = batch["codepoints"].to(self.device)
        font_meta = batch["font_meta"].to(self.device)

        with self._autocast_context():
            loss = self.model(images, codepoints, font_meta)
        return loss, {
            "loss": loss.detach().float(),
        }

    def _fixed_noise(self, t_val: int, shape) -> torch.Tensor:
        """Deterministic noise for a fixed timestep (seeded by ``t_val``)."""
        gen = torch.Generator(device="cpu").manual_seed(VAL_LOSS_SEED + t_val)
        return torch.randn(shape, generator=gen).to(self.device)

    def _log_banded_val_loss(self) -> None:
        """Timestep-banded held-out denoising loss (EMA weights, fixed t/eps).

        Runs on its own cadence (``--val-loss-every``) because it is much cheaper
        than the 50-step sampling validation: one forward pass per fixed
        timestep, no sampling loop, no CFG.  The fixed glyphs and fixed noise
        make the curve a smooth function of the weights, so a plateau (or a
        rise, with train loss still falling) is readable where the sampled-image
        metrics are too noisy.
        """
        if not self.val_loss_every or self.global_step % self.val_loss_every != 0:
            return

        x0 = self.val_loss_gt.to(self.device).float()
        codepoints = self.val_loss_cp.to(self.device)
        font_meta = self.val_loss_fm.to(self.device)

        with torch.no_grad():
            for band, t_vals in self.val_loss_timesteps.items():
                per_t = []
                for t_val in t_vals:
                    t = torch.full(
                        (x0.shape[0],), t_val, dtype=torch.long, device=self.device
                    )
                    noise = self._fixed_noise(t_val, x0.shape)
                    mse = self.ema.model.p_losses_unweighted(
                        x0, codepoints, font_meta, t, noise
                    )
                    per_t.append(mse.mean())
                self.write_scalar(
                    f"Validation/val_loss_{band}", torch.stack(per_t).mean()
                )

    def _critic(self):
        """Lazily load the content critic on first validation use."""
        if self.critic is None and self.critic_bank is not None:
            from hrothgar.generation_critic import GenerationCritic

            self.critic = GenerationCritic(self.critic_bank, device=self.device)
        return self.critic

    def _style_critic(self):
        """Lazily load the style critic (DINO patch-token bank) on first use."""
        if self.style_critic is None and self.style_bank is not None:
            from hrothgar.generation_critic import StyleCritic

            self.style_critic = StyleCritic(self.style_bank, device=self.device)
        return self.style_critic

    def post_train_step(self):
        self._log_banded_val_loss()
        if self.global_step % self.validation_every != 0:
            return

        self.model.eval()
        with torch.no_grad():
            critic = self._critic()
            style_critic = self._style_critic()
            content_errs, style_errs, skeleton_errs = [], [], []
            content_scorables, style_scorables = [], []
            l1s, ssims = [], []
            bbox_ious, l1_shapes, ssim_shapes, blanks = [], [], [], []
            for batch in itertools.islice(self.val_loader, self.validation_batches):
                codepoints = batch["codepoints"].to(self.device)
                instance_ids = batch["instance_ids"]
                font_meta = batch["font_meta"].to(self.device)
                gts = batch["images"].to(self.device).float()

                with self._autocast_context():
                    recs = self.ema.model.sample(codepoints, font_meta)
                # Metrics in fp32 (SSIM is precision-sensitive).
                recs = recs.float().clamp(0.0, 1.0)
                n = recs.shape[0]
                cps = [self.maker.cp_list[i] for i in codepoints.tolist()]
                paths = [self.maker.instances[i.item()].path for i in instance_ids]

                # Content critic (cross-codepoint DINO margin).
                ce = torch.zeros(n, dtype=torch.bool, device=self.device)
                c_sc = torch.zeros(n, dtype=torch.bool, device=self.device)
                if critic is not None and critic.has_thresholds:
                    scorable = [j for j, cp in enumerate(cps) if cp in critic.bank_codepoints]
                    if scorable:
                        c_sc[scorable] = True
                        ce[scorable] = critic.score(
                            recs[scorable], [cps[j] for j in scorable]
                        )["content_error"].to(self.device)
                content_errs.append(ce)
                content_scorables.append(c_sc)

                # Style critic (DINO patch-token mean-cosine vs the font's bank).
                se = torch.zeros(n, dtype=torch.bool, device=self.device)
                s_sc = torch.zeros(n, dtype=torch.bool, device=self.device)
                if style_critic is not None:
                    s_idx = [j for j, p in enumerate(paths) if p in style_critic.path_to_idx]
                    if s_idx:
                        s_sc[s_idx] = True
                        se[s_idx] = style_critic.error(recs[s_idx], [paths[j] for j in s_idx])
                style_errs.append(se)
                style_scorables.append(s_sc)

                l1s.append(F.l1_loss(recs, gts))
                ssims.append(self.ssim(recs, gts))

                # Per-image layout (ink-bbox IoU) and shape (crop-to-ink)
                # metrics, so background agreement can't mask overfitting.
                skel_batch = []
                for rec, gt in zip(recs, gts):
                    rec, gt = rec[0], gt[0]  # (H, W)
                    gt_mask = _ink_mask(gt)
                    pred_mask = _ink_mask(rec)
                    blanks.append((~pred_mask.any()).float().item())
                    bbox_ious.append(
                        _bbox_iou(_tight_bbox(gt_mask), _tight_bbox(pred_mask))
                    )
                    l1_shape, ssim_shape = _shape_metrics(rec, gt, gt_mask, self.ssim)
                    l1_shapes.append(l1_shape)
                    ssim_shapes.append(ssim_shape)
                    hd = hausdorff_distance(rec, gt)
                    # Blank (NaN) counts as a structural failure.
                    skel_batch.append(hd != hd or hd > SKELETON_HAUSDORFF_THRESHOLD)
                skeleton_errs.append(torch.tensor(skel_batch, dtype=torch.bool, device=self.device))

            l1 = torch.stack(l1s).mean()
            ssim = torch.stack(ssims).mean()
            bbox_iou = torch.tensor(bbox_ious).mean()
            l1_shape = torch.stack(l1_shapes).mean()
            ssim_shape = torch.stack(ssim_shapes).mean()
            blank_rate = torch.tensor(blanks).mean()
            self.write_scalar("Validation/L1", l1)
            self.write_scalar("Validation/SSIM_placed", ssim)
            self.write_scalar("Validation/bbox_iou", bbox_iou)
            self.write_scalar("Validation/L1_shape", l1_shape)
            self.write_scalar("Validation/SSIM_shape", ssim_shape)
            self.write_scalar("Validation/blank_rate", blank_rate)

            content_err = torch.cat(content_errs)
            style_err = torch.cat(style_errs)
            skeleton_err = torch.cat(skeleton_errs)
            content_sc = torch.cat(content_scorables)
            style_sc = torch.cat(style_scorables)
            if content_sc.any():
                self.write_scalar(
                    "Validation/content_error_rate",
                    content_err[content_sc].float().mean(),
                )
            if style_sc.any():
                self.write_scalar(
                    "Validation/style_error_rate",
                    style_err[style_sc].float().mean(),
                )
            self.write_scalar(
                "Validation/skeleton_error_rate", skeleton_err.float().mean()
            )
            # Proportion of validation glyphs passing all three critics (over
            # glyphs where content and style are both scoreable).
            ok_mask = content_sc & style_sc
            if ok_mask.any():
                ok = ~(content_err | style_err | skeleton_err)
                self.write_scalar(
                    "Validation/critic_ok_rate", ok[ok_mask].float().mean()
                )

            self.writer.add_scalar(
                "LearningRate",
                self.optimizer.param_groups[0]["lr"],
                self.global_step,
            )

            # Both GT and generated glyphs are already in the same per-font
            # frame, so there's no separate placement step — checkpoint on the
            # frame SSIM directly.
            self.checkpoint_if_best(ssim)
            self.visualize()

        self.model.train()

    def visualize(self):
        batch = self.maker.random_val_batch(8)
        n = min(8, batch["images"].shape[0])
        codepoints = batch["codepoints"][:n].to(self.device)
        instance_ids = batch["instance_ids"][:n].to(self.device)
        font_meta = batch["font_meta"][:n].to(self.device)
        gts = batch["images"][:n].to(self.device).float()

        with torch.no_grad(), self._autocast_context():
            recs = self.ema.model.sample(codepoints, font_meta)
        recs = recs.float().clamp(0.0, 1.0)

        # Critic verdicts.  A glyph that passes all three critics is tinted
        # green; otherwise it is tinted red and gets a white-on-red label in
        # the bottom-right spelling out which critics fired (C=content,
        # S=style, K=skeleton).  Codepoints the critic has no bank for (e.g.
        # ₹) read as clean.
        content_flags = [False] * n
        style_flags = [False] * n
        critic = self._critic()
        if critic is not None and critic.has_thresholds:
            actual_cps = [self.maker.cp_list[i.item()] for i in codepoints]
            scorable = [j for j, cp in enumerate(actual_cps) if cp in critic.bank_codepoints]
            if scorable:
                ce = critic.score(recs[scorable], [actual_cps[j] for j in scorable])["content_error"]
                for k, j in enumerate(scorable):
                    content_flags[j] = bool(ce[k])
        style_critic = self._style_critic()
        if style_critic is not None:
            paths = [self.maker.instances[i.item()].path for i in instance_ids]
            s_idx = [j for j, p in enumerate(paths) if p in style_critic.path_to_idx]
            if s_idx:
                se = style_critic.error(recs[s_idx], [paths[j] for j in s_idx])
                for k, j in enumerate(s_idx):
                    style_flags[j] = bool(se[k])
        skeleton_flags = [False] * n
        for j in range(n):
            hd = hausdorff_distance(recs[j, 0], gts[j, 0])
            skeleton_flags[j] = (hd != hd) or (hd > SKELETON_HAUSDORFF_THRESHOLD)

        labels: list[str] = []
        colors_list = []
        for j in range(n):
            lab = (
                ("C" if content_flags[j] else "")
                + ("S" if style_flags[j] else "")
                + ("K" if skeleton_flags[j] else "")
            )
            labels.append(lab)
            colors_list.append(
                torch.tensor(
                    CRITIC_COLORS["clean"] if not lab else CRITIC_COLORS["fail"],
                    device=self.device,
                )
            )
        colors = torch.stack(colors_list)

        # A second codepoint from each instance, as a style reference for the
        # eye, plus the (family, weight, style) identity of each row.
        rng = random.Random(self.maker.split_seed)
        refs, text_lines = [], []
        for i in range(n):
            inst = self.maker.instances[instance_ids[i].item()]
            target_cp = self.maker.cp_list[codepoints[i].item()]
            avail = sorted(set(inst.codepoints) - {target_cp})
            ref_cp = rng.choice(avail) if avail else target_cp
            ref_img, _ = render(
                inst.font,
                codepoint=ref_cp,
                size=self.maker.image_size,
                axis_position=inst.axis_position,
                frame=inst.frame,
            )
            refs.append(ref_img.unsqueeze(0))
            text_lines.append(
                f"{inst.family} [{inst.style} {inst.weight}] "
                f"| target {chr(target_cp)!r} U+{target_cp:04X} "
                f"| ref {chr(ref_cp)!r} U+{ref_cp:04X}"
            )
        refs = torch.stack(refs).to(self.device)

        # gts/refs stay grayscale (tiled to RGB); recs are colour-coded and
        # labelled with the critics that fired.
        grid = torch.cat(
            [
                gts.repeat(1, 3, 1, 1),
                refs.repeat(1, 3, 1, 1),
                _draw_critic_labels(_tint_glyphs(recs, colors), labels),
            ],
            dim=0,
        )
        self.writer.add_image(
            "Validation/gt_ref_recon",
            torchvision.utils.make_grid(grid, nrow=n),
            self.global_step,
        )
        text_lines.append(
            "legend (recon row): green=clean; red label=C(content)/S(style)/"
            "K(skeleton) error"
        )
        self.writer.add_text(
            "Validation/pairs", "\n".join(text_lines), self.global_step
        )


def _parse_strata(spec: str) -> dict[str, float]:
    """Parse a ``'sans:0.25,serif:0.25,...'`` stratum-fraction spec.

    An empty spec returns an empty dict, which lets
    :data:`~hrothgar.dataset.StratifiedFontSampler.DEFAULT_STRATA` apply.
    """
    out: dict[str, float] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, frac = part.split(":")
        out[name.strip()] = float(frac)
    return out


# ══════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    import sys

    DEFAULT_MODEL_PATH = "models/fontid_diffusion.pth"

    parser = argparse.ArgumentParser(
        description="Train factorized font-ID diffusion model"
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=os.environ.get("GOOGLE_FONTS_REPO"),
        help="Path to the Google Fonts repository",
    )
    parser.add_argument("--tag", type=str, help="Tag for the training run")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow training with uncommitted changes",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Micro-batches to accumulate per optimizer step "
        "(effective batch size = batch_size * grad_accum_steps)",
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument(
        "--character-set",
        type=str,
        default="LATIN_KERNEL",
        help="Name of a character set in hrothgar.dataset (default LATIN_KERNEL)",
    )
    parser.add_argument(
        "--extra-codepoints",
        type=str,
        default="",
        help="Extra codepoints to add to the vocabulary (a string of chars, e.g. '₹')",
    )
    parser.add_argument(
        "--remove-codepoints",
        type=str,
        default="",
        help="Codepoints to remove from the vocabulary (e.g. 'ga' for bimodal g/a)",
    )
    parser.add_argument(
        "--oversample-codepoints",
        type=str,
        default="",
        help="Codepoints to oversample in training (e.g. '₹')",
    )
    parser.add_argument(
        "--oversample-factor",
        type=int,
        default=20,
        help="Duplication factor for --oversample-codepoints",
    )
    parser.add_argument(
        "--num-instances",
        type=int,
        required=True,
        help="Number of stratified training instances (the dataset size). "
        "There is deliberately no 'all instances' mode — the raw library "
        "is unbalanced, so you must choose a (balanced) size.",
    )
    parser.add_argument(
        "--subset-strata",
        type=str,
        default="",
        help="Stratum fractions, e.g. "
        "'sans:0.25,serif:0.25,display:0.2,script:0.2,handwriting:0.1'",
    )
    parser.add_argument(
        "--instance-strategy",
        type=str,
        default="default",
        help="Unit-eligibility strategy (default | text_only)",
    )
    parser.add_argument(
        "--max-per-unit",
        type=int,
        default=3,
        help="Max instances per (family, style) sampling unit",
    )
    parser.add_argument(
        "--avg-instances",
        type=float,
        default=1.6,
        help="Target instances per selected (family, style) unit",
    )
    parser.add_argument(
        "--target-frac",
        type=float,
        default=0.7,
        help="Fraction of selected families that must contain ₹",
    )
    parser.add_argument(
        "--no-prefer-multi-target",
        dest="prefer_multi_target",
        action="store_false",
        help="Do not prefer families that can supply multiple contrasting ₹ instances",
    )
    parser.add_argument(
        "--no-replacement",
        dest="replacement",
        action="store_false",
        help="Cap the subset at distinct capacity instead of oversampling to fill quotas",
    )
    parser.add_argument("--subset-seed", type=int, default=1234)
    parser.add_argument(
        "--heldout-fraction",
        type=float,
        default=0.25,
        help="Fraction of fonts to hold out per codepoint",
    )
    parser.add_argument(
        "--min-train-fonts-per-codepoint",
        type=int,
        default=20,
        help="Minimum training fonts kept per codepoint",
    )
    parser.add_argument("--split-seed", type=int, default=1234)
    parser.add_argument("--target-steps", type=int, default=600_000)
    parser.add_argument("--learning-rate", type=float, default=3.24e-5)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW weight decay applied to conv/linear weights only "
        "(embeddings, biases and norms are excluded)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=2000,
        help="Linear LR warmup steps before the cosine decay begins",
    )
    parser.add_argument(
        "--lr-min-ratio",
        type=float,
        default=0.0,
        help="Cosine-decay floor as a fraction of --learning-rate (0 = anneal to 0)",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Global gradient-norm clip (0 disables)",
    )
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument(
        "--dim-mults",
        type=str,
        default="1,2,4,8",
        help="Comma-separated UNet channel multipliers (VecFusion uses 1,2,3,4)",
    )
    parser.add_argument(
        "--style-emb-dim",
        type=int,
        default=1024,
        help="Width of the family/style conditioning embeddings (decoupled from --dim)",
    )
    parser.add_argument(
        "--cond-mlp-hidden",
        type=int,
        default=None,
        help="Width of the shared conditioning projection (0/None = per-block MLP)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout between UNet residual blocks (feature regularization)",
    )
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--sampling-timesteps", type=int, default=50)
    parser.add_argument(
        "--min-snr-gamma",
        type=float,
        default=0.0,
        help="Min-SNR loss weighting gamma (<= 0 disables, uniform)",
    )
    parser.add_argument(
        "--glyphloss-weight",
        type=float,
        default=0.0,
        help="Edge-weighted glyphloss on predicted x0 at low-noise steps (0 disables)",
    )
    parser.add_argument(
        "--glyphloss-snr-gate",
        type=float,
        default=1.0,
        help="Apply glyphloss only where SNR = alpha/(1-alpha) exceeds this",
    )
    parser.add_argument(
        "--cond-drop-prob",
        type=float,
        default=0.1,
        help="Classifier-free guidance: fraction of training samples whose "
        "conditioning is dropped (0 disables CFG)",
    )
    parser.add_argument(
        "--cond-scale",
        type=float,
        default=2.0,
        help="Classifier-free guidance scale at sampling (1.0 = no guidance)",
    )
    parser.add_argument(
        "--rescaled-phi",
        type=float,
        default=0.0,
        help="CFG rescaling interpolation (0 = no rescaling, 1 = full rescale)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp32", "bf16"],
        default="bf16",
        help="Training precision (bf16 = AMP, fp32 = no AMP)",
    )
    parser.add_argument("--validation-every", type=int, default=2500)
    parser.add_argument("--validation-batches", type=int, default=20)
    parser.add_argument(
        "--val-loss-every",
        type=int,
        default=1000,
        help="Cadence for the timestep-banded held-out denoising loss (0 disables)",
    )
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--critic-bank",
        type=str,
        default="models/generation_critic",
        help="Directory of the generation-critic bank (bank.npz + thresholds.json); "
        "content/skeleton-error rates are logged at validation when present",
    )

    argv = sys.argv[1:]

    # Resolve --model-path first so we can read any previous run's sidecar and
    # use its recorded command-line arguments as defaults for this invocation.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    probe_args, _ = probe.parse_known_args(argv)
    apply_cli_defaults(parser, load_cli_defaults(probe_args.model_path))

    args = parser.parse_args(argv)
    if not args.dataset_path:
        raise ValueError("GOOGLE_FONTS_REPO not set and --dataset-path not given")

    # Record the raw (pre-transform) command-line arguments so the training loop
    # can persist them to the sidecar and a later resume can reload them.
    args.cli_args = vars(args).copy()

    # Resolve the named character set.
    import hrothgar.dataset as ds

    args.character_set = getattr(ds, args.character_set, None)
    if args.character_set is None:
        raise ValueError(f"unknown character set: {args.character_set}")

    # Parse codepoint strings into int lists / oversample dict.
    args.extra_codepoints = [ord(c) for c in args.extra_codepoints]
    args.remove_codepoints = [ord(c) for c in args.remove_codepoints]
    oversample_cps = [ord(c) for c in args.oversample_codepoints]
    args.oversample_codepoints = {cp: args.oversample_factor for cp in oversample_cps}

    # Parse the optional stratum-fraction spec.
    args.subset_strata = _parse_strata(args.subset_strata)

    # Parse the comma-separated dim_mults spec into a tuple of ints.
    args.dim_mults = tuple(int(x) for x in args.dim_mults.split(","))

    loop = FontIdTrainingLoop(args)
    loop.train()
