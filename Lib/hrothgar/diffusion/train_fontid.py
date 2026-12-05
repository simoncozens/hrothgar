"""Training loop for the factorized (codepoint, font-ID) diffusion model.

The real thing: a full Google Fonts dataset with a codepoint-based train/val
split (hold out ``(font, codepoint)`` pairs), training the VecFusion
"incomplete fonts" recipe and validating on the held-out pairs.
"""

from __future__ import annotations

import itertools
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchmetrics.image import StructuralSimilarityIndexMeasure

from hrothgar.diffusion.config import FontIdDiffusionConfig
from hrothgar.diffusion.dataset_fontid import FontIdDatasetMaker
from hrothgar.diffusion.fontid import build_fontid_model
from hrothgar.render import (
    GEOMETRY_NAMES,
    NORMALIZED,
    Frame,
    crop_placed_to_frame,
    place_glyph,
    render,
)
from hrothgar.utils import (
    EMA,
    EMA_DECAY,
    TrainingLoop,
    apply_cli_defaults,
    load_cli_defaults,
    optimizer_param_groups,
)


# Tight frame for the placed-back metric: the glyph region (not the full 2em
# placement canvas), so the metric is sensitive to shape + scale/position rather
# than being swamped by the identical white background.
PLACED_FRAME = Frame(-0.2, 1.2, -0.2, 1.2)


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

        config = FontIdDiffusionConfig(
            image_size=train_args.image_size,
            num_codepoints=maker.num_codepoints,
            num_families=maker.num_families,
            num_style_buckets=maker.num_style_buckets,
            dim=train_args.dim,
            dim_mults=train_args.dim_mults,
            style_emb_dim=train_args.style_emb_dim,
            cond_mlp_hidden=train_args.cond_mlp_hidden,
            timesteps=train_args.timesteps,
            sampling_timesteps=train_args.sampling_timesteps,
            learning_rate=train_args.learning_rate,
            weight_decay=train_args.weight_decay,
            warmup_steps=train_args.warmup_steps,
            geometry_loss_weight=train_args.geometry_weight,
            geometry_std=maker.geometry_std,
            min_snr_gamma=train_args.min_snr_gamma,
            cond_drop_prob=train_args.cond_drop_prob,
            cond_scale=train_args.cond_scale,
            rescaled_phi=train_args.rescaled_phi,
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
        self.geometry_weight = train_args.geometry_weight
        self.base_lr = train_args.learning_rate
        self.warmup_steps = train_args.warmup_steps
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

        self.target_steps = train_args.target_steps
        self.validation_every = train_args.validation_every
        self.validation_batches = train_args.validation_batches
        self.num_epochs = (self.target_steps // max(len(self.train_loader), 1)) + 1
        self.validation_direction = "higher"  # maximize held-out placed SSIM

    def _autocast_context(self):
        if not self.use_amp:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _set_lr(self) -> float:
        """Linear LR warmup from 0 to ``base_lr`` over ``warmup_steps``."""
        if self.warmup_steps > 0:
            frac = min(1.0, (self.global_step + 1) / self.warmup_steps)
            lr = self.base_lr * frac
        else:
            lr = self.base_lr
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def train_step(self, batch):
        self._set_lr()
        images = batch["images"].to(self.device)
        codepoints = batch["codepoints"].to(self.device)
        font_meta = batch["font_meta"].to(self.device)
        geometry = batch["geometry"].to(self.device)

        with self._autocast_context():
            diffusion_loss, x0_pred, t = self.model.forward_with_x0(
                images, codepoints, font_meta
            )
            geometry_loss = self.model.geometry_loss(
                codepoints, font_meta, x0_pred, geometry,
                weight=self.model.diffusion.geometry_weight(t),
            )
            loss = diffusion_loss + self.geometry_weight * geometry_loss
        return loss, {
            "loss": loss.detach().float(),
            "diffusion": diffusion_loss.detach().float(),
            "geometry": geometry_loss.detach().float(),
        }

    def post_train_step(self):
        if self.global_step % self.validation_every != 0:
            return

        self.model.eval()
        with torch.no_grad():
            l1s, ssims = [], []
            geo_mses, geo_per_value = [], []
            placed_ssims = []
            for batch in itertools.islice(self.val_loader, self.validation_batches):
                codepoints = batch["codepoints"].to(self.device)
                font_meta = batch["font_meta"].to(self.device)
                gts = batch["images"].to(self.device).float()
                geometry = batch["geometry"].to(self.device).float()

                with self._autocast_context():
                    recs = self.ema.model.sample(codepoints, font_meta)
                    pred_geometry = self.ema.model.predict_geometry(
                        codepoints, font_meta, recs
                    )
                # Metrics in fp32 (SSIM is precision-sensitive).
                recs = recs.float().clamp(0.0, 1.0)
                pred_geometry = pred_geometry.float()
                l1s.append(F.l1_loss(recs, gts))
                ssims.append(self.ssim(recs, gts))
                geo_mses.append(F.mse_loss(pred_geometry, geometry))
                geo_per_value.append(((pred_geometry - geometry) ** 2).mean(0))
                placed_ssims.append(
                    self._placed_ssim(recs, gts, pred_geometry, geometry)
                )

            l1 = torch.stack(l1s).mean()
            ssim = torch.stack(ssims).mean()
            self.write_scalar("Validation/L1", l1)
            self.write_scalar("Validation/SSIM", ssim)
            self.writer.add_scalar(
                "LearningRate",
                self.optimizer.param_groups[0]["lr"],
                self.global_step,
            )

            geometry_mse = torch.stack(geo_mses).mean()
            self.write_scalar("Validation/geometry_mse", geometry_mse)
            per_value = torch.stack(geo_per_value).mean(0)
            for name, value in zip(GEOMETRY_NAMES, per_value):
                self.write_scalar(f"Validation/geometry_{name}", value)

            # Checkpoint on the *placed-back* glyph (shape + placement), not the
            # crop-to-ink square: that is the artifact inference actually ships.
            placed_ssim = torch.stack(placed_ssims).mean()
            self.write_scalar("Validation/SSIM_placed", placed_ssim)
            self.checkpoint_if_best(placed_ssim)
            self.visualize()

        self.model.train()

    def _placed_ssim(self, recs, gts, pred_geometry, geometry) -> torch.Tensor:
        """SSIM between glyphs placed back on the baseline (pred vs GT geometry).

        Places each glyph, then re-frames both into a tight frame so the glyph
        (not the mostly-white 2em canvas) fills the image.  This penalises
        scale/position/advance errors in addition to shape.  SSIM (rather than
        LPIPS) is used because it is non-negative and grayscale-appropriate:
        LPIPS's VGG features are out-of-distribution for glyphs and can go
        negative, which breaks ``lower is better`` checkpointing.
        """
        recs_np = recs.detach().cpu().numpy()[:, 0]
        gts_np = gts.detach().cpu().numpy()[:, 0]
        pred_geo = pred_geometry.detach().cpu().numpy()
        gt_geo = geometry.detach().cpu().numpy()

        pred_cells, gt_cells = [], []
        for rec, gt, pg, gg in zip(recs_np, gts_np, pred_geo, gt_geo):
            p_canvas, _, _, _ = place_glyph(rec, pg.tolist())
            g_canvas, _, _, _ = place_glyph(gt, gg.tolist())
            pred_cells.append(
                torch.from_numpy(
                    crop_placed_to_frame(p_canvas, PLACED_FRAME, size=128)
                )
            )
            gt_cells.append(
                torch.from_numpy(
                    crop_placed_to_frame(g_canvas, PLACED_FRAME, size=128)
                )
            )
        pred = torch.stack(pred_cells).unsqueeze(1).to(self.device)
        gt = torch.stack(gt_cells).unsqueeze(1).to(self.device)
        return self.ssim(pred, gt)

    def visualize(self):
        batch = self.maker.random_val_batch(8)
        n = min(8, batch["images"].shape[0])
        codepoints = batch["codepoints"][:n].to(self.device)
        instance_ids = batch["instance_ids"][:n].to(self.device)
        font_meta = batch["font_meta"][:n].to(self.device)
        gts = batch["images"][:n].to(self.device).float()
        geometry = batch["geometry"][:n]  # (n, 5) GT geometry (CPU)

        with torch.no_grad(), self._autocast_context():
            recs = self.ema.model.sample(codepoints, font_meta)
            pred_geometry = self.ema.model.predict_geometry(
                codepoints, font_meta, recs
            )
        recs = recs.float().clamp(0.0, 1.0)
        pred_geometry = pred_geometry.float()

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
                frame=NORMALIZED,
            )
            refs.append(ref_img.unsqueeze(0))
            text_lines.append(
                f"{inst.family} [{inst.style} {inst.weight}] "
                f"| target {chr(target_cp)!r} U+{target_cp:04X} "
                f"| ref {chr(ref_cp)!r} U+{ref_cp:04X}"
            )
        refs = torch.stack(refs).to(self.device)

        grid = torch.cat([gts, refs, recs], dim=0)
        self.writer.add_image(
            "Validation/gt_ref_recon",
            torchvision.utils.make_grid(grid, nrow=n),
            self.global_step,
        )
        self.writer.add_text(
            "Validation/pairs", "\n".join(text_lines), self.global_step
        )

        self._geometry_montage(gts, recs, geometry, pred_geometry, n)

    def _geometry_montage(self, gts, recs, geometry, pred_geometry, n):
        """Denormalize each glyph with its geometry and place it on the baseline.

        Top row: GT images placed with GT geometry.  Bottom row: predicted images
        placed with predicted geometry.  Blue lines mark the X origin (vertical)
        and baseline (horizontal); a green line marks the advance width.
        """
        gts_np = gts.cpu().numpy()[:, 0]  # (n, H, W)
        recs_np = recs.cpu().numpy()[:, 0]
        gt_geo = (
            geometry.numpy()
            if isinstance(geometry, torch.Tensor)
            else np.asarray(geometry)
        )
        pred_geo = pred_geometry.cpu().numpy()

        cells = []
        for i in range(n):
            cells.append(self._place_rgb(gts_np[i], gt_geo[i]))
        for i in range(n):
            cells.append(self._place_rgb(recs_np[i], pred_geo[i]))

        grid = torchvision.utils.make_grid(torch.stack(cells), nrow=n)
        self.writer.add_image("Validation/geometry_placed", grid, self.global_step)

    @staticmethod
    def _place_rgb(image: np.ndarray, geometry: np.ndarray) -> torch.Tensor:
        """Place a single glyph and overlay origin/baseline/advance markers."""
        canvas, origin_x, baseline_y, advance_x = place_glyph(image, geometry.tolist())
        rgb = np.repeat(canvas[..., None], 3, axis=2)  # (H, W, 3) grayscale

        thickness = 2
        rgb[:, origin_x : origin_x + thickness] = (0.0, 0.0, 1.0)  # X origin (blue)
        rgb[baseline_y : baseline_y + thickness, :] = (0.0, 0.0, 1.0)  # baseline (blue)
        rgb[:, advance_x : advance_x + thickness] = (0.0, 1.0, 0.0)  # advance (green)

        return torch.from_numpy(rgb).float().permute(2, 0, 1)  # (3, H, W)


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
        default=0.0,
        help="Weight decay applied to conv/linear weights only "
        "(embeddings, biases and norms are excluded)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=2000,
        help="Linear LR warmup steps (then hold constant at --learning-rate)",
    )
    parser.add_argument(
        "--geometry-weight",
        type=float,
        default=0.1,
        help="Weight of the geometry regression objective (unit variance labels)",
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
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--sampling-timesteps", type=int, default=50)
    parser.add_argument(
        "--min-snr-gamma",
        type=float,
        default=5.0,
        help="Min-SNR loss weighting gamma (<= 0 disables, uniform)",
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
        default=0.7,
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
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)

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
