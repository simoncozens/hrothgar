"""Tests for generic gradient accumulation in ``hrothgar.utils.TrainingLoop``
and its integration with ``FontIdDiffusionModel`` / diffusion training scripts.
"""

from __future__ import annotations

import argparse
import copy
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from hrothgar.diffusion.config import FontIdDiffusionConfig
from hrothgar.diffusion.fontid import build_fontid_model
from hrothgar.utils import (
    EMA,
    LOG_EVERY_STEPS,
    SaveLoadModel,
    TrainingLoop,
    apply_cli_defaults,
    load_cli_defaults,
    optimizer_param_groups,
)


class _RecordingWriter:
    """In-memory stand-in for TensorBoard ``SummaryWriter``."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []
        self.flushed = 0
        self.closed = False

    def add_scalar(self, tag: str, value: float, global_step: int = 0) -> None:
        self.scalars.append((tag, float(value), int(global_step)))

    def flush(self) -> None:
        self.flushed += 1

    def close(self) -> None:
        self.closed = True


class _ToyModel(SaveLoadModel):
    """Small deterministic network with LayerNorm (no BatchNorm)."""

    def __init__(self, d_in: int = 8, d_hidden: int = 16, d_out: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ToyLoop(TrainingLoop):
    """Minimal ``TrainingLoop`` subclass bypassing git/TensorBoard setup."""

    def __init__(
        self,
        model: SaveLoadModel,
        loader,
        *,
        grad_accum_steps: int = 1,
        target_steps: int = 10,
        lr: float = 1e-2,
        weight_decay: float = 0.01,
        warmup_steps: int = 5,
        grad_clip: float = 1.0,
        use_ema: bool = True,
        model_path: str = "",
        global_step: int = 0,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.writer = _RecordingWriter()
        self.epoch = 0
        self.global_step = global_step
        self.model_path = model_path
        self.model = model.to(self.device)
        self.ema = EMA(self.model, decay=0.99) if use_ema else None
        self.grad_accum_steps = grad_accum_steps
        self.train_loader = loader
        self.test_loader = loader
        self.target_steps = target_steps
        self.num_epochs = max(
            1, ((target_steps * max(grad_accum_steps, 1)) // max(len(loader), 1)) + 1
        )
        self.validation_direction = "lower"
        self.validation_metric = float("inf")

        self.base_lr = lr
        self.min_lr = lr * 0.1
        self.warmup_steps = warmup_steps
        self.grad_clip_norm = grad_clip
        self.optimizer = torch.optim.AdamW(
            optimizer_param_groups(self.model, weight_decay),
            lr=lr,
        )

        # Instrumentation for assertions.
        self.train_step_calls = 0
        self.clip_calls = 0
        self.post_step_global_steps: list[int] = []
        self.pre_clip_grad_norms: list[float] = []
        self.lrs_at_step: list[float] = []
        self.grads_none_in_post_step: list[bool] = []
        self.ema_update_steps: list[int] = []

    def _set_lr(self) -> float:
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
        self.clip_calls += 1
        self.lrs_at_step.append(self.optimizer.param_groups[0]["lr"])
        if self.grad_clip_norm:
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip_norm
            )
            self.pre_clip_grad_norms.append(float(norm.item()))

    def _update_ema(self) -> None:
        if self.ema is not None:
            self.ema_update_steps.append(self.global_step)
            self.ema.update(self.model, self.global_step)

    def train_step(self, batch):
        self.train_step_calls += 1
        self._set_lr()
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        pred = self.model(x)
        loss = F.mse_loss(pred, y)
        return loss, {"loss": loss.detach()}

    def post_train_step(self) -> None:
        self.post_step_global_steps.append(self.global_step)
        self.grads_none_in_post_step.append(
            all(p.grad is None for p in self.model.parameters())
        )


def _make_dataset(n: int, d_in: int = 8, d_out: int = 4, dtype=torch.float64):
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(n, d_in, generator=gen, dtype=dtype)
    y = torch.randn(n, d_out, generator=gen, dtype=dtype)
    return TensorDataset(x, y)


def _assert_models_close(m1: nn.Module, m2: nn.Module, *, atol: float, rtol: float):
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, atol=atol, rtol=rtol, msg=f"param {n1}")


def test_exact_equivalence_fp64_multi_step_with_clip_ema_lr():
    """``batch=3, accum=4`` must match ``batch=12, accum=1`` over 30 steps
    (crossing ``LOG_EVERY_STEPS``) for weights, EMA, optimizer moments,
    pre-clip gradient norms, LR schedule, and logged TensorBoard losses.
    """
    torch.manual_seed(0)
    base_model = _ToyModel().double()
    ds = _make_dataset(n=120, dtype=torch.float64)

    full_loader = DataLoader(ds, batch_size=12, shuffle=False, drop_last=True)
    micro_loader = DataLoader(ds, batch_size=3, shuffle=False, drop_last=True)

    target_steps = LOG_EVERY_STEPS + 5  # 30 steps, crosses LOG_EVERY_STEPS=25
    full_loop = _ToyLoop(
        copy.deepcopy(base_model),
        full_loader,
        grad_accum_steps=1,
        target_steps=target_steps,
        grad_clip=0.5,  # tight enough to actually trigger clipping
    )
    accum_loop = _ToyLoop(
        copy.deepcopy(base_model),
        micro_loader,
        grad_accum_steps=4,
        target_steps=target_steps,
        grad_clip=0.5,
    )

    full_loop.train()
    accum_loop.train()

    assert full_loop.global_step == target_steps
    assert accum_loop.global_step == target_steps
    assert accum_loop.train_step_calls == target_steps * 4
    assert accum_loop.clip_calls == target_steps
    assert accum_loop.ema_update_steps == list(range(target_steps))
    assert accum_loop.post_step_global_steps == list(range(1, target_steps + 1))

    # Weights and EMA shadow weights match to machine precision in fp64.
    _assert_models_close(full_loop.model, accum_loop.model, atol=1e-11, rtol=1e-10)
    _assert_models_close(
        full_loop.ema.model, accum_loop.ema.model, atol=1e-11, rtol=1e-10
    )

    # Optimizer state (step count and moments) matches.
    s_full = full_loop.optimizer.state_dict()["state"]
    s_accum = accum_loop.optimizer.state_dict()["state"]
    assert s_full.keys() == s_accum.keys()
    for k in s_full:
        torch.testing.assert_close(s_full[k]["step"], s_accum[k]["step"])
        torch.testing.assert_close(
            s_full[k]["exp_avg"], s_accum[k]["exp_avg"], atol=1e-11, rtol=1e-10
        )
        torch.testing.assert_close(
            s_full[k]["exp_avg_sq"], s_accum[k]["exp_avg_sq"], atol=1e-11, rtol=1e-10
        )

    # Pre-clip gradient norms and LR schedule match on every optimizer step.
    assert accum_loop.lrs_at_step == pytest.approx(full_loop.lrs_at_step, rel=1e-12)
    assert accum_loop.pre_clip_grad_norms == pytest.approx(
        full_loop.pre_clip_grad_norms, rel=1e-10, abs=1e-11
    )
    # Confirm clipping actually fired during the test.
    assert any(g > 0.5 for g in full_loop.pre_clip_grad_norms)

    # Logged TensorBoard losses match (not scaled by K!).
    assert len(full_loop.writer.scalars) == len(accum_loop.writer.scalars) >= 1
    for (t1, v1, s1), (t2, v2, s2) in zip(
        full_loop.writer.scalars, accum_loop.writer.scalars
    ):
        assert t1 == t2 == "Losses/loss"
        assert s1 == s2
        assert v2 == pytest.approx(v1, rel=1e-10, abs=1e-11)


def test_grad_clipping_happens_after_accumulation_not_per_microbatch():
    """Two micro-batches with huge opposite gradients that nearly cancel:
    clipping after accumulation leaves the small averaged gradient unclipped,
    whereas clipping per micro-batch would distort the update.
    """

    class _Linear1D(SaveLoadModel):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w * x

    # d/dw [mean((w*1 - y)^2)] at w=0 is -2 * mean(y).
    # Micro-batch 1: y = +50.0 -> grad = -100.0
    # Micro-batch 2: y = -49.9 -> grad = +99.8
    # Full-batch mean grad = -0.1 (norm 0.1 < clip 1.0 -> NOT clipped!).
    x = torch.ones(2, 1, dtype=torch.float64)
    y = torch.tensor([[50.0], [-49.9]], dtype=torch.float64)
    ds = TensorDataset(x, y)

    full_loop = _ToyLoop(
        _Linear1D(),
        DataLoader(ds, batch_size=2, shuffle=False),
        grad_accum_steps=1,
        target_steps=1,
        grad_clip=1.0,
        weight_decay=0.0,
        warmup_steps=1,
    )
    accum_loop = _ToyLoop(
        _Linear1D(),
        DataLoader(ds, batch_size=1, shuffle=False),
        grad_accum_steps=2,
        target_steps=1,
        grad_clip=1.0,
        weight_decay=0.0,
        warmup_steps=1,
    )

    full_loop.train()
    accum_loop.train()

    assert accum_loop.clip_calls == 1
    assert accum_loop.pre_clip_grad_norms[0] == pytest.approx(0.1, abs=1e-12)
    assert full_loop.pre_clip_grad_norms[0] == pytest.approx(0.1, abs=1e-12)
    _assert_models_close(full_loop.model, accum_loop.model, atol=1e-12, rtol=1e-12)


def test_epoch_boundary_carry_over_non_divisible():
    """When ``len(train_loader) % grad_accum_steps != 0``, partial windows carry
    across epoch boundaries so every optimizer step sees the exact full batch.
    """
    torch.manual_seed(1)
    base_model = _ToyModel().double()

    # 5 micro-batches of size 2 per epoch -> 10 samples per epoch.
    # Repeat 3 epochs = 15 micro-batches; 4 optimizer steps of K=3 consume 12
    # micro-batches (carrying 2 across epoch 0->1 and 1 across epoch 1->2).
    ds_epoch = _make_dataset(n=10, dtype=torch.float64)
    micro_loader = DataLoader(ds_epoch, batch_size=2, shuffle=False, drop_last=True)

    # Equivalent flattened stream of 3 epochs batched at size 6 (K=1).
    x_all = ds_epoch.tensors[0].repeat(3, 1)
    y_all = ds_epoch.tensors[1].repeat(3, 1)
    full_loader = DataLoader(
        TensorDataset(x_all, y_all), batch_size=6, shuffle=False, drop_last=True
    )

    full_loop = _ToyLoop(
        copy.deepcopy(base_model), full_loader, grad_accum_steps=1, target_steps=4
    )
    accum_loop = _ToyLoop(
        copy.deepcopy(base_model), micro_loader, grad_accum_steps=3, target_steps=4
    )

    full_loop.train()
    accum_loop.train()

    assert accum_loop.global_step == 4
    assert accum_loop.train_step_calls == 12
    _assert_models_close(full_loop.model, accum_loop.model, atol=1e-11, rtol=1e-10)
    _assert_models_close(
        full_loop.ema.model, accum_loop.ema.model, atol=1e-11, rtol=1e-10
    )


def test_epoch_boundary_loader_smaller_than_accum_steps():
    """When ``len(train_loader) < grad_accum_steps``, accumulation spans
    multiple epochs without hanging or taking undersized tail steps.
    """
    torch.manual_seed(2)
    base_model = _ToyModel().double()

    # 2 micro-batches per epoch, K=5, target_steps=2 -> 10 micro-batches (5 epochs).
    ds_epoch = _make_dataset(n=4, dtype=torch.float64)
    micro_loader = DataLoader(ds_epoch, batch_size=2, shuffle=False, drop_last=True)

    x_all = ds_epoch.tensors[0].repeat(5, 1)
    y_all = ds_epoch.tensors[1].repeat(5, 1)
    full_loader = DataLoader(
        TensorDataset(x_all, y_all), batch_size=10, shuffle=False, drop_last=True
    )

    full_loop = _ToyLoop(
        copy.deepcopy(base_model), full_loader, grad_accum_steps=1, target_steps=2
    )
    accum_loop = _ToyLoop(
        copy.deepcopy(base_model), micro_loader, grad_accum_steps=5, target_steps=2
    )

    full_loop.train()
    accum_loop.train()

    assert accum_loop.global_step == 2
    assert accum_loop.train_step_calls == 10
    assert accum_loop.epoch == 5
    _assert_models_close(full_loop.model, accum_loop.model, atol=1e-11, rtol=1e-10)


def test_loss_logging_mean_and_unaligned_resume():
    """Logged TensorBoard losses must be the true mean across micro-batches
    (never multiplied by ``grad_accum_steps``), even when resuming from a
    ``global_step`` that is not a multiple of ``LOG_EVERY_STEPS``.
    """

    class _ConstantLossLoop(_ToyLoop):
        def __init__(self, values: list[float], **kwargs):
            super().__init__(**kwargs)
            self._values = values
            self._idx = 0

        def train_step(self, batch):
            val = self._values[self._idx % len(self._values)]
            self._idx += 1
            x, _ = batch
            # Dummy differentiable loss equal to ``val`` in value.
            out = self.model(x).sum() * 0.0 + val
            return out, {"loss": torch.tensor(val, dtype=torch.float32)}

    ds = _make_dataset(n=16, dtype=torch.float32)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    # Fresh run: micro-batch losses cycle [1, 2, 3, 4] -> mean 2.5 per step.
    loop = _ConstantLossLoop(
        [1.0, 2.0, 3.0, 4.0],
        model=_ToyModel(),
        loader=loader,
        grad_accum_steps=4,
        target_steps=LOG_EVERY_STEPS,
    )
    loop.train()
    assert loop.writer.scalars == [("Losses/loss", pytest.approx(2.5), LOG_EVERY_STEPS)]

    # Resumed at global_step=10 -> logs after 15 steps at global_step=25.
    resumed = _ConstantLossLoop(
        [1.0, 2.0, 3.0, 4.0],
        model=_ToyModel(),
        loader=loader,
        grad_accum_steps=4,
        target_steps=LOG_EVERY_STEPS,
        global_step=10,
    )
    resumed.train()
    assert resumed.writer.scalars == [
        ("Losses/loss", pytest.approx(2.5), LOG_EVERY_STEPS)
    ]


def test_zero_grad_cleanliness_before_during_and_after():
    """Pre-existing grads are cleared before training; grads are ``None`` during
    ``post_train_step()`` (freeing VRAM before validation) and after exit,
    including on exception mid-accumulation.
    """
    torch.manual_seed(3)
    base_model = _ToyModel().double()
    ds = _make_dataset(n=24, dtype=torch.float64)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    clean = _ToyLoop(
        copy.deepcopy(base_model), loader, grad_accum_steps=3, target_steps=2
    )
    dirty_model = copy.deepcopy(base_model)
    for p in dirty_model.parameters():
        p.grad = torch.full_like(p, 999.0)
    dirty = _ToyLoop(dirty_model, loader, grad_accum_steps=3, target_steps=2)

    clean.train()
    dirty.train()

    # Pre-existing garbage gradients did not pollute step 1.
    _assert_models_close(clean.model, dirty.model, atol=1e-12, rtol=1e-12)
    # Gradients were cleared before post_train_step() ran.
    assert dirty.grads_none_in_post_step == [True, True]
    assert all(p.grad is None for p in dirty.model.parameters())
    assert dirty.writer.closed

    # Exception mid-accumulation window still clears grads and closes writer.
    class _ExplodingLoop(_ToyLoop):
        def train_step(self, batch):
            if self.train_step_calls == 2:
                raise RuntimeError("boom mid-window")
            return super().train_step(batch)

    exploding = _ExplodingLoop(
        copy.deepcopy(base_model), loader, grad_accum_steps=4, target_steps=2
    )
    with pytest.raises(RuntimeError, match="boom mid-window"):
        exploding.train()
    assert all(p.grad is None for p in exploding.model.parameters())
    assert exploding.writer.closed


def test_invalid_grad_accum_steps_raises():
    ds = _make_dataset(n=8, dtype=torch.float32)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    for bad in (0, -1, -5):
        loop = _ToyLoop(_ToyModel(), loader, grad_accum_steps=bad, target_steps=1)
        with pytest.raises(ValueError, match="grad_accum_steps must be >= 1"):
            loop.train()


def test_checkpoint_and_resume_across_different_grad_accum_steps(tmp_path: Path):
    """Checkpointing after N steps at ``(bs=2, accum=4)`` and resuming at
    ``(bs=4, accum=2)`` (same effective batch size 8) matches an uninterrupted
    ``(bs=8, accum=1)`` run.
    """
    torch.manual_seed(4)
    base_model = _ToyModel().double()
    ds = _make_dataset(n=64, dtype=torch.float64)  # 8 full batches of size 8
    ckpt = tmp_path / "toy.pth"

    # Reference: 8 uninterrupted steps at bs=8, accum=1.
    ref = _ToyLoop(
        copy.deepcopy(base_model),
        DataLoader(ds, batch_size=8, shuffle=False),
        grad_accum_steps=1,
        target_steps=8,
    )
    ref.train()

    # Split run, part 1: first 32 samples -> 4 steps at bs=2, accum=4.
    ds_part1 = TensorDataset(ds.tensors[0][:32], ds.tensors[1][:32])
    ds_part2 = TensorDataset(ds.tensors[0][32:], ds.tensors[1][32:])

    part1 = _ToyLoop(
        copy.deepcopy(base_model),
        DataLoader(ds_part1, batch_size=2, shuffle=False),
        grad_accum_steps=4,
        target_steps=4,
        model_path=str(ckpt),
    )
    part1.train()
    part1.checkpoint_if_best(torch.tensor(0.5))

    # Split run, part 2: resume into a fresh loop at bs=4, accum=2 for steps 4..8.
    part2 = _ToyLoop(
        _ToyModel().double(),
        DataLoader(ds_part2, batch_size=4, shuffle=False),
        grad_accum_steps=2,
        target_steps=8,
        model_path=str(ckpt),
    )
    # Mirror TrainingLoop.__init__ resume sequence.
    part2.model.load(str(ckpt), device=part2.device, strict=False)
    restored_ema = part2._load_train_state()
    assert restored_ema is True
    assert part2.global_step == 4

    part2.train()
    assert part2.global_step == 8
    _assert_models_close(ref.model, part2.model, atol=1e-11, rtol=1e-10)
    _assert_models_close(ref.ema.model, part2.ema.model, atol=1e-11, rtol=1e-10)


def test_cli_args_sidecar_roundtrip_grad_accum_steps(tmp_path: Path):
    """``--grad-accum-steps`` persists into ``.conf.json`` ``cli_args`` and
    restores cleanly via ``load_cli_defaults`` / ``apply_cli_defaults``.
    """
    model_path = tmp_path / "fontid.pth"
    cfg = FontIdDiffusionConfig(num_codepoints=10, num_families=5)
    cfg.save_sidecar(model_path, extra={"cli_args": {"grad_accum_steps": 7}})

    parser = argparse.ArgumentParser()
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    apply_cli_defaults(parser, load_cli_defaults(model_path))

    # Resumed without flag -> uses sidecar default 7.
    assert parser.parse_args([]).grad_accum_steps == 7
    # Explicit CLI override still wins.
    assert parser.parse_args(["--grad-accum-steps", "4"]).grad_accum_steps == 4


def test_bf16_loss_scaling_avoids_mantissa_truncation():
    """Dividing a bf16 scalar loss by ``grad_accum_steps=7`` in fp32 avoids the
    ~0.4% bf16 rounding error on ``1/7``.
    """

    class _ScaleModel(SaveLoadModel):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w * x

    class _Bf16LossLoop(_ToyLoop):
        def train_step(self, batch):
            x, _ = batch
            # Return a bfloat16 scalar loss deliberately.
            loss = (self.model(x).mean()).to(torch.bfloat16)
            return loss, {"loss": loss.detach()}

    # 7 identical micro-batches of x=1.0 -> exact d(mean loss)/dw = 1.0.
    ds = TensorDataset(torch.ones(7, 1), torch.zeros(7, 1))
    loop = _Bf16LossLoop(
        _ScaleModel(),
        DataLoader(ds, batch_size=1, shuffle=False),
        grad_accum_steps=7,
        target_steps=1,
        grad_clip=100.0,
        weight_decay=0.0,
        warmup_steps=1,
    )
    loop.train()
    # In bf16, 7 * bf16(1/7) = 7 * 0.142578125 = 0.998046875 (error ~2e-3).
    # Casting to fp32 before dividing gives 1.0000000 within 1e-6.
    assert loop.pre_clip_grad_norms[0] == pytest.approx(1.0, abs=1e-5)


class _DeterministicFontIdLoop(TrainingLoop):
    """Drives a real ``FontIdDiffusionModel`` through ``TrainingLoop.train()``
    with deterministic ``(t, noise)`` so full-batch and accumulated-batch runs
    are directly comparable.
    """

    def __init__(
        self,
        model: SaveLoadModel,
        loader,
        *,
        grad_accum_steps: int,
        target_steps: int,
        device: torch.device,
        use_amp: bool = False,
        lr: float = 1e-3,
        grad_clip: float = 1.0,
    ) -> None:
        self.device = device
        self.writer = _RecordingWriter()
        self.epoch = 0
        self.global_step = 0
        self.model_path = ""
        self.model = model.to(device)
        self.ema = EMA(self.model, decay=0.99)
        self.grad_accum_steps = grad_accum_steps
        self.train_loader = loader
        self.test_loader = loader
        self.target_steps = target_steps
        self.num_epochs = max(1, (target_steps * grad_accum_steps) // len(loader) + 1)
        self.validation_direction = "higher"
        self.validation_metric = float("-inf")
        self.use_amp = use_amp
        self.grad_clip_norm = grad_clip
        self.optimizer = torch.optim.AdamW(
            optimizer_param_groups(self.model, weight_decay=0.01),
            lr=lr,
            fused=(device.type == "cuda"),
        )

    def _clip_gradients(self) -> None:
        if self.grad_clip_norm:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

    def train_step(self, batch):
        imgs, cps, fm, t, noise = [b.to(self.device) for b in batch]
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.use_amp
            else nullcontext()
        )
        with ctx:
            x_start = imgs * 2.0 - 1.0
            loss = self.model.diffusion.p_losses(x_start, t, cps, fm, noise=noise)
        return loss, {"loss": loss.detach().float()}


def _make_fontid_problem(
    n_samples: int = 24, image_size: int = 32, num_cp: int = 8, num_fam: int = 6
):
    gen = torch.Generator().manual_seed(123)
    imgs = torch.rand(n_samples, 1, image_size, image_size, generator=gen)
    cps = torch.randint(0, num_cp, (n_samples,), generator=gen)
    fams = torch.randint(0, num_fam, (n_samples,), generator=gen)
    styles = torch.randint(0, 2, (n_samples,), generator=gen)
    fm = torch.stack([fams, styles], dim=-1).float()
    t = torch.randint(0, 100, (n_samples,), generator=gen)
    noise = torch.randn(imgs.shape, generator=gen)

    cfg = FontIdDiffusionConfig(
        image_size=image_size,
        num_codepoints=num_cp,
        num_families=num_fam,
        dim=16,
        dim_mults=(1, 2),
        attn_dim_head=8,
        style_emb_dim=32,
        dropout=0.0,
        timesteps=100,
        min_snr_gamma=5.0,
        self_condition=False,
        cond_drop_prob=0.0,
        glyphloss_weight=0.0,
    )
    torch.manual_seed(99)
    model = build_fontid_model(cfg)
    ds = TensorDataset(imgs, cps, fm, t, noise)
    return model, ds


def test_fontid_diffusion_model_grad_accum_equivalence_cpu():
    """Real ``FontIdDiffusionModel`` (with ``GRADIENT_CHECKPOINTING=True``,
    min-SNR weighting, factorized embeddings, SDPA attention, AdamW decay groups,
    gradient clipping, and EMA): ``bs=2, accum=4`` matches ``bs=8, accum=1``.
    """
    base_model, ds = _make_fontid_problem(n_samples=24)
    device = torch.device("cpu")

    full_loop = _DeterministicFontIdLoop(
        copy.deepcopy(base_model),
        DataLoader(ds, batch_size=8, shuffle=False, drop_last=True),
        grad_accum_steps=1,
        target_steps=3,
        device=device,
    )
    accum_loop = _DeterministicFontIdLoop(
        copy.deepcopy(base_model),
        DataLoader(ds, batch_size=2, shuffle=False, drop_last=True),
        grad_accum_steps=4,
        target_steps=3,
        device=device,
    )

    full_loop.train()
    accum_loop.train()

    assert full_loop.global_step == accum_loop.global_step == 3
    _assert_models_close(full_loop.model, accum_loop.model, atol=1e-5, rtol=1e-4)
    _assert_models_close(
        full_loop.ema.model, accum_loop.ema.model, atol=1e-5, rtol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fontid_diffusion_model_grad_accum_bf16_cuda():
    """Real ``FontIdDiffusionModel`` on CUDA with bf16 autocast, fused AdamW,
    gradient checkpointing, and non-power-of-two ``grad_accum_steps=7``
    (matching 64 -> 448): accumulated gradients match full-batch gradients and
    multi-step training stays tightly aligned.
    """
    base_model, ds = _make_fontid_problem(n_samples=28)
    device = torch.device("cuda")

    # 1. Capture pre-clip accumulated gradients on step 1 for direct comparison
    #    (AdamW's sign sensitivity around g≈0 can amplify tiny bf16/cuDNN
    #    rounding noise on a single near-zero element by 2*lr, whereas the
    #    gradient vector itself should agree to bf16 precision).
    captured_grads: dict[str, torch.Tensor] = {}

    class _CapturingFontIdLoop(_DeterministicFontIdLoop):
        def __init__(self, key: str, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._key = key

        def _clip_gradients(self) -> None:
            if self._key not in captured_grads:
                captured_grads[self._key] = torch.cat(
                    [p.grad.detach().clone().flatten() for p in self.model.parameters() if p.grad is not None]
                )
            super()._clip_gradients()

    full_loop = _CapturingFontIdLoop(
        "full",
        copy.deepcopy(base_model),
        DataLoader(ds, batch_size=14, shuffle=False, drop_last=True),
        grad_accum_steps=1,
        target_steps=2,
        device=device,
        use_amp=True,
    )
    accum_loop = _CapturingFontIdLoop(
        "accum",
        copy.deepcopy(base_model),
        DataLoader(ds, batch_size=2, shuffle=False, drop_last=True),
        grad_accum_steps=7,
        target_steps=2,
        device=device,
        use_amp=True,
    )

    full_loop.train()
    accum_loop.train()

    assert full_loop.global_step == accum_loop.global_step == 2
    for p in accum_loop.model.parameters():
        assert torch.isfinite(p).all()

    g_full = captured_grads["full"]
    g_accum = captured_grads["accum"]
    cos = F.cosine_similarity(g_full, g_accum, dim=0).item()
    rel_l2 = (g_full - g_accum).norm().item() / g_full.norm().item()
    norm_ratio = g_accum.norm().item() / g_full.norm().item()
    assert cos > 0.9999
    assert rel_l2 < 5e-3
    assert norm_ratio == pytest.approx(1.0, abs=5e-3)

    # Whole-model parameter trajectory stays tightly aligned across steps.
    w_full = torch.cat([p.detach().flatten() for p in full_loop.model.parameters()])
    w_accum = torch.cat([p.detach().flatten() for p in accum_loop.model.parameters()])
    assert (w_full - w_accum).norm().item() / w_full.norm().item() < 5e-3
