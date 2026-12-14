from __future__ import annotations

import copy
import datetime
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def torch_setup() -> torch.device:
    """Set random seeds and configure torch for reproducibility and performance."""
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
        torch.backends.cudnn.benchmark = True
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    torch.set_float32_matmul_precision("high")
    return device


def progress_values(loss_info: dict[str, torch.Tensor]):
    """Convert scalar loss tensors to pkbar's expected ``[(name, value), ...]`` format."""
    return [(key, float(value.detach().cpu())) for key, value in loss_info.items()]


def optimizer_param_groups(model, weight_decay: float):
    """Split parameters into decay / no-decay groups for AdamW.

    Weight decay is applied only to Conv2d/Linear *weights*.  Everything else —
    embeddings, normalization scales (e.g. the vendored ``RMSNorm.g``), biases
    and standalone parameters like ``null_cond`` — is excluded, because decaying
    those biases them toward zero (a per-font embedding row shrinks on every
    step, which is exactly wrong for identity vectors).
    """
    decay: list = []
    no_decay: list = []
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            if module.weight is not None and module.weight.requires_grad:
                decay.append(module.weight)
            if module.bias is not None and module.bias.requires_grad:
                no_decay.append(module.bias)
        else:
            for _, param in module.named_parameters(recurse=False):
                if param.requires_grad:
                    no_decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def git_short_sha() -> str | None:
    """Return the short git commit SHA of the hrothgar checkout, or ``None``.

    Used to stamp model sidecar JSON files so a checkpoint can be traced back
    to the exact code revision that produced it.  Returns ``None`` (rather than
    raising) when git is unavailable or the checkout is not a repository.
    """
    repo_root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    sha = result.stdout.strip()
    return sha or None


def load_cli_defaults(model_path) -> dict[str, object]:
    """Load the ``cli_args`` record from a model's ``.conf.json`` sidecar.

    Returns an empty dict when there is no sidecar, when the sidecar predates the
    ``cli_args`` field, or when it can't be parsed — in which case the caller
    falls back to requiring the flags on the command line.
    """
    sidecar = Path(str(model_path)).with_suffix(".conf.json")
    if not sidecar.exists():
        return {}
    try:
        with sidecar.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return dict(data.get("cli_args") or {})


def apply_cli_defaults(parser, defaults: dict[str, object]) -> None:
    """Set argparse defaults from a sidecar so a resumed run reproduces its
    original hyperparameters without re-specifying every flag.

    ``defaults`` maps argument *dest* names to values.  Mutating ``action.default``
    (and clearing ``required``) makes argparse fill in the value for any argument
    not given on the command line, while an explicitly-passed flag still wins.
    """
    for action in parser._actions:
        dest = getattr(action, "dest", None)
        if dest in defaults:
            action.default = defaults[dest]
            action.required = False


def check_git_clean_and_get_commit_hash(train_args) -> str:
    """Check that the git repository is clean and return the current commit hash."""
    try:
        allow_dirty = bool(getattr(train_args, "allow_dirty", False))
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        if result.stdout.strip() and not allow_dirty:
            raise RuntimeError(
                "Git repository has uncommitted changes. Please commit or stash them before training."
            )
        commit_hash_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return commit_hash_result.stdout.strip()
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Git command failed: {e.stderr.strip()}") from e


class SaveLoadModel(torch.nn.Module):
    """A simple interface for models that can be saved and loaded from disk."""

    def save(self, path: str):
        """Save the model to the given path."""
        torch.save(self.state_dict(), path)

    def load(self, path: str, device: torch.device, strict: bool = True):
        """Load the model from the given path."""
        state_dict = torch.load(path, map_location=device)
        self.load_state_dict(state_dict, strict=strict)


# Sync and flush scalar loss logging to TensorBoard this often (in training
# steps).  Amortizing the CPU sync removes the per-step cudaDeviceSynchronize
# that would otherwise stall the CPU and leave the GPU idle between steps.
LOG_EVERY_STEPS = 25

# EMA decay for the diffusion trainers' shadow weights.
EMA_DECAY = 0.999


class EMA:
    """Exponential moving average of a model's weights (a deep-copied shadow).

    The shadow model is only ever used for validation/sampling; it is never
    trained directly, just moved toward the live model each step.
    """

    def __init__(self, model: torch.nn.Module, decay: float = EMA_DECAY):
        self.decay = decay
        self.model = copy.deepcopy(model)
        self.model.eval()

    def update(self, model: torch.nn.Module, step: int) -> None:
        # Warm the decay rate up from a small value so the shadow doesn't lag
        # behind early training on random-init weights (min(decay, (1+s)/(10+s))).
        decay = min(self.decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for ema_p, p in zip(self.model.parameters(), model.parameters()):
                ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)

    def sync_from(self, model: torch.nn.Module) -> None:
        """Reset the shadow to ``model``'s current weights (used on resume)."""
        self.model.load_state_dict(model.state_dict())


class TrainingLoop:
    """A little mini Keras"""

    target_steps: int | None = None  # Set in post_init based on canary mode
    num_epochs: int
    model_path: str
    validation_metric: float
    validation_direction: str  # Set in post_init
    model: SaveLoadModel  # Set in post_init
    optimizer: torch.optim.Optimizer  # Set in post_init
    train_loader: torch.utils.data.DataLoader  # Set in post_init
    test_loader: torch.utils.data.DataLoader  # Set in post_init
    grad_accum_steps: int = 1

    def __init__(self, train_args):
        from torch.utils.tensorboard import SummaryWriter

        self.device = torch_setup()
        git_tag = check_git_clean_and_get_commit_hash(train_args)
        run_id = f"logs/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{git_tag}"
        if train_args.tag:
            run_id += f"-{train_args.tag}"

        self.writer = SummaryWriter(log_dir=run_id)
        self.epoch = 0
        self.global_step = 0
        self.model_path = train_args.model_path
        self.ema = None  # set by subclasses in post_init
        self.grad_accum_steps = int(getattr(train_args, "grad_accum_steps", 1))
        if self.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}"
            )
        self.post_init(train_args)
        if self.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}"
            )
        if self.validation_direction == "higher":
            self.validation_metric = float("-inf")
        else:
            self.validation_metric = float("inf")
        if Path(self.model_path).exists():
            print(
                f"Model file {self.model_path} already exists, loading it before training."
            )
            self.model.load(self.model_path, device=self.device, strict=False)
            ema_restored = self._load_train_state()
            if self.ema is not None and not ema_restored:
                # Fallback for pre-``ema_model`` sidecars: no accumulated shadow
                # on disk, so seed the shadow from the just-restored live model.
                self.ema.sync_from(self.model)

    def _train_state_path(self) -> str:
        return str(self.model_path) + ".train_state"

    def _load_train_state(self) -> bool:
        """Restore optimizer, step counters and (if present) the EMA shadow.

        The model checkpoint stores only weights; without this, a resume creates a
        fresh optimizer (Adam re-accumulates its second-moment estimate → a
        several-thousand-step transient) and resets the step counter (which would
        restart any step-dependent loss schedule).

        Returns True when the EMA shadow was restored from the sidecar, so the
        caller can skip re-syncing it from the live model (which would discard the
        accumulated EMA).  Sidecars written before the ``ema_model`` key was added
        return False so the caller falls back to ``sync_from``.
        """
        path = Path(self._train_state_path())
        if not path.exists():
            return False
        restored_ema = False
        try:
            state = torch.load(path, map_location=self.device)
            if "live_model" in state:
                self.model.load_state_dict(state["live_model"], strict=False)
            self.optimizer.load_state_dict(state["optimizer"])
            self.global_step = int(state.get("global_step", self.global_step))
            self.epoch = int(state.get("epoch", self.epoch))
            self.validation_metric = state.get(
                "validation_metric", self.validation_metric
            )
            if self.ema is not None and "ema_model" in state:
                self.ema.model.load_state_dict(state["ema_model"], strict=False)
                restored_ema = True
            print(f"Restored training state (step {self.global_step}) from {path}.")
        except Exception as exc:  # stale state after an architecture change
            print(
                f"Could not restore training state ({exc}); "
                "starting with a fresh optimizer and step counter."
            )
        return restored_ema

    def must_stop(self):
        if self.target_steps is None:
            return False
        return self.global_step >= self.target_steps

    def checkpoint_if_best(self, validation_returned: torch.Tensor) -> bool:
        is_best = False
        if self.validation_direction == "higher":
            is_best = validation_returned > self.validation_metric
        else:
            is_best = validation_returned < self.validation_metric
        if is_best:
            self.validation_metric = validation_returned.item()
            if self.ema is not None:
                self.ema.model.save(self.model_path)
            else:
                self.model.save(self.model_path)

        # Persist the training position (live model + optimizer + EMA shadow)
        # every validation, not only on a new best.  Saving it only on best
        # left the sidecar stale during overfitting, so a resume silently
        # rewound both the live model and the EMA to the last-improvement step.
        state = {
            "live_model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "validation_metric": self.validation_metric,
        }
        if self.ema is not None:
            state["ema_model"] = self.ema.model.state_dict()
        torch.save(state, self._train_state_path())
        return bool(is_best)

    def post_train_step(self):
        pass

    def post_train_epoch(self):
        pass

    def _update_ema(self):
        if self.ema is not None:
            self.ema.update(self.model, self.global_step)

    def _clip_gradients(self) -> None:
        """Hook for gradient clipping, called once per optimizer step after
        all micro-batch gradients have been accumulated and before
        ``optimizer.step()``.

        The base loop does nothing; subclasses override this (e.g. fontid clips
        the global gradient norm before the optimizer step).
        """

    def validation(self):
        pass

    def train_step(self, batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Perform a single training step on a batch of data. Must be implemented by subclass.

        Returns:
            loss: The scalar loss tensor to backpropagate.
            loss_info: A dictionary of individual loss terms for logging.
        """
        raise NotImplementedError("train_step must be implemented by subclass")

    def post_init(self, train_args):
        """Set up the model, data loaders, optimizer, and other training components. This is separated from __init__ so that it can be overridden in canary mode to use a smaller dataset and fewer steps."""
        raise NotImplementedError("post_init must be implemented by subclass")

    def train(self):
        """Run the training loop until ``must_stop()`` is true.

        Supports gradient accumulation via ``self.grad_accum_steps`` (default 1):
        ``grad_accum_steps`` equal-sized micro-batches are forward/backward-passed
        and their accumulated fp32 gradients are divided by ``grad_accum_steps``
        before a single ``_clip_gradients()``, ``optimizer.step()``,
        ``_update_ema()``, and ``post_train_step()``.  Dividing ``p.grad`` after
        accumulation (rather than ``loss / grad_accum_steps`` before backward)
        avoids bf16/fp16 mantissa truncation on non-power-of-two accumulation
        counts (e.g. ``1/7``).  ``global_step`` (and therefore LR schedules, EMA
        warmup, ``target_steps``, ``LOG_EVERY_STEPS``, and validation cadences)
        counts *optimizer steps*.  Accumulation carries seamlessly across epoch
        boundaries so every optimizer step sees the exact target effective batch
        size.
        """
        if len(self.train_loader) == 0:
            raise ValueError("Training loader is empty; cannot start training.")
        if self.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}"
            )
        import pkbar

        accum_steps = self.grad_accum_steps
        try:
            # Accumulate loss scalars on-device and sync them to the CPU only
            # every ``LOG_EVERY_STEPS`` optimizer steps.  The per-step ``.cpu()``
            # the old code did forced a cudaDeviceSynchronize on every step,
            # stalling the CPU and idling the GPU between steps.  ``last_values``
            # carries the previous sync's floats so pkbar still advances every
            # micro-batch.
            running: dict[str, torch.Tensor] = {}
            running_steps = 0
            accum_info: dict[str, torch.Tensor] = {}
            micro_step = 0
            last_values: list[tuple[str, float]] = []

            self.optimizer.zero_grad(set_to_none=True)
            while not self.must_stop():
                kbar = pkbar.Kbar(
                    target=len(self.train_loader),
                    epoch=self.epoch,
                    num_epochs=self.num_epochs,
                )
                self.model.train()
                for i, batch in enumerate(self.train_loader):
                    if self.must_stop():
                        break
                    loss, loss_info = self.train_step(batch)
                    loss.backward()

                    for key, value in loss_info.items():
                        val = value.detach()
                        if val.dtype in (torch.float16, torch.bfloat16):
                            val = val.float()
                        accum_info[key] = accum_info.get(key, 0.0) + val
                    micro_step += 1

                    if micro_step == accum_steps:
                        if accum_steps > 1:
                            with torch.no_grad():
                                for group in self.optimizer.param_groups:
                                    for p in group["params"]:
                                        if p.grad is not None:
                                            p.grad.div_(accum_steps)
                        self._clip_gradients()
                        self.optimizer.step()
                        self._update_ema()
                        self.optimizer.zero_grad(set_to_none=True)

                        self.global_step += 1
                        for key, value in accum_info.items():
                            running[key] = running.get(key, 0.0) + (
                                value / accum_steps
                            )
                        accum_info = {}
                        micro_step = 0
                        running_steps += 1

                        if self.global_step % LOG_EVERY_STEPS == 0:
                            last_values = [
                                (key, value.item() / running_steps)
                                for key, value in running.items()
                            ]
                            for key, mean in last_values:
                                self.writer.add_scalar(
                                    "Losses/" + key, mean, global_step=self.global_step
                                )
                            running = {}
                            running_steps = 0
                        kbar.update(i, values=last_values)
                        if self.global_step % 100 == 0:
                            self.writer.flush()
                        self.post_train_step()
                    else:
                        kbar.update(i, values=last_values)
                self.post_train_epoch()
                self.epoch += 1
                self.validation()
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.writer.close()

    def write_scalar(self, name: str, value: torch.Tensor):
        self.writer.add_scalar(
            name, float(value.detach().cpu()), global_step=self.global_step
        )


def device(name: str | None = None) -> torch.device:
    """Resolve a ``--device`` argument (``None``/``auto`` = pick the best available)."""
    if name in (None, "", "auto"):
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
