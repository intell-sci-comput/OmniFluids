from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import torch


THIS_DIR = Path(__file__).resolve().parent
CHANNEL3DV7_DIR = THIS_DIR.parent
DATA_DIR = CHANNEL3DV7_DIR / "data"
DEFAULT_DATASET_DIR = (DATA_DIR / "dataset_128_highre_re2k5k_t2_val_v1").resolve()

try:
    from .sampler import Init_generation  # type: ignore
except ImportError:
    try:
        from sampler import Init_generation  # type: ignore
    except ImportError:
        _teacher_dir = str((CHANNEL3DV7_DIR / "pretrain").resolve())
        if _teacher_dir not in sys.path:
            sys.path.insert(0, _teacher_dir)
        from sampler import Init_generation  # type: ignore


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def timestamp() -> str:
    now = time.localtime()
    return f"{now.tm_mon}_{now.tm_mday}_{now.tm_hour}_{now.tm_min}_{now.tm_sec}"


def make_model_name(cfg) -> str:
    file_stem = str(getattr(cfg, "file_name", "") or "").strip().replace("/", "_").replace(" ", "_")
    file_suffix = f"-{file_stem}" if file_stem else ""
    return (
        f"net-seed-{cfg.seed}-steps-{cfg.output_steps}-mx-{cfg.modes_x}-my-{cfg.modes_y}-mz-{cfg.modes_z}"
        f"-w-{cfg.width}-layers-{cfg.n_layers}-grid-{cfg.ny}x{cfg.nx}x{cfg.nz}{file_suffix}-{timestamp()}"
    )


def build_paths(base_dir: Path, file_name: str, model_name: str) -> Dict[str, Path]:
    log_dir = ensure_dir(base_dir / "log" / f"log_{file_name}")
    model_dir = ensure_dir(base_dir / "model")
    return {
        "log_dir": log_dir,
        "model_dir": model_dir,
        "history_csv": log_dir / f"history-{model_name}.csv",
        "config_json": log_dir / f"config-{model_name}.json",
        "summary_json": log_dir / f"summary-{model_name}.json",
        "best_ckpt": model_dir / f"{model_name}-best.pt",
        "last_ckpt": model_dir / f"{model_name}-last.pt",
    }


def safe_torch_load(path: Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception:
        return torch.load(path, map_location=map_location)


def unwrap_sample_payload(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict-like sample payload, got {type(payload)!r}")
    if "sample" in payload and isinstance(payload["sample"], dict):
        return payload["sample"]
    return payload


def load_sample_file(path: Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    payload = safe_torch_load(path, map_location=map_location)
    return unwrap_sample_payload(payload)


def compute_uniform_step_gap(time_points: torch.Tensor, target_dt: float, atol: float = 1.0e-6) -> int:
    if time_points.numel() < 2:
        raise ValueError("time_points must contain at least two entries.")
    source_dt = float((time_points[1] - time_points[0]).item())
    ratio = target_dt / max(source_dt, 1.0e-12)
    step_gap = int(round(ratio))
    if step_gap <= 0 or not math.isclose(step_gap * source_dt, target_dt, rel_tol=0.0, abs_tol=atol):
        raise ValueError(
            f"target_dt={target_dt} is not an integer multiple of source_dt={source_dt}. "
            "Please align the saved sample interval with the student rollout_dt."
        )
    return step_gap


def coarsen_case_timepoints(case: Dict[str, Any], target_dt: float) -> Dict[str, Any]:
    out = dict(case)
    time_points = case.get("time_points", None)
    trajectory = case.get("trajectory_true", None)
    if not torch.is_tensor(time_points) or not torch.is_tensor(trajectory):
        raise ValueError("Expected sample to contain tensor time_points and trajectory_true.")

    step_gap = compute_uniform_step_gap(time_points, target_dt)
    indices = torch.arange(0, time_points.numel(), step_gap, dtype=torch.long)
    if indices[-1].item() != time_points.numel() - 1:
        raise ValueError(
            f"Final time {float(time_points[-1].item()):.6f} is not aligned with target_dt={target_dt}."
        )

    coarse_tp = time_points.index_select(0, indices).detach().cpu().float()
    coarse_traj = trajectory.index_select(-2, indices).detach().cpu().float()

    out["time_points"] = coarse_tp
    out["trajectory_true"] = coarse_traj
    out["u0"] = coarse_traj[..., 0, :].detach().cpu().float()
    out["uT"] = coarse_traj[..., -1, :].detach().cpu().float()

    data_cfg = dict(out.get("data_cfg", {}))
    data_cfg["record_steps"] = max(0, int(coarse_tp.numel()) - 1)
    data_cfg["record_dt"] = float(target_dt)
    data_cfg["T"] = float(coarse_tp[-1].item()) if coarse_tp.numel() > 0 else float(target_dt)
    out["data_cfg"] = data_cfg
    out["student_rollout_dt"] = float(target_dt)
    out["student_step_gap"] = int(step_gap)
    return out


def discover_latest_sample(dataset_dir: Path, split: str) -> Optional[Path]:
    candidates = sorted(dataset_dir.glob(f"sample_{split}_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def sample_log_uniform_viscosity(
    batch_size: int,
    re_range: Sequence[float],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    log_re_min = math.log10(float(re_range[0]))
    log_re_max = math.log10(float(re_range[1]))
    log_visc = -log_re_min - (log_re_max - log_re_min) * torch.rand(batch_size, device=device, dtype=dtype)
    return 10 ** log_visc


def build_param_tensor(
    visc: torch.Tensor,
    ubulk: torch.Tensor,
    *,
    pressure_grad: float | torch.Tensor = 0.0,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    visc = torch.as_tensor(visc, dtype=dtype, device=device).reshape(-1)
    ubulk = torch.as_tensor(ubulk, dtype=dtype, device=device).reshape(-1)
    pg = torch.as_tensor(pressure_grad, dtype=dtype, device=device)
    if pg.numel() == 1:
        pg = pg.expand_as(visc)
    else:
        pg = pg.reshape(-1)
        if pg.shape[0] != visc.shape[0]:
            raise ValueError("pressure_grad must be scalar or match batch size")
    return torch.stack([visc, ubulk, pg], dim=-1)


def relative_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    return torch.norm(pred_flat - target_flat, dim=1) / torch.norm(target_flat, dim=1).clamp_min(eps)


def field_correlation(pred: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    pred_centered = pred_flat - pred_flat.mean(dim=1, keepdim=True)
    target_centered = target_flat - target_flat.mean(dim=1, keepdim=True)
    numer = torch.sum(pred_centered * target_centered, dim=1)
    denom = torch.sqrt(
        torch.sum(pred_centered.square(), dim=1) * torch.sum(target_centered.square(), dim=1)
    ).clamp_min(eps)
    return numer / denom


def infer_case_meta(sample: Dict[str, Any]) -> Dict[str, Any]:
    u0 = sample["u0"]
    if u0.ndim == 4:
        ny, nx, nz = u0.shape[:3]
    elif u0.ndim == 5:
        ny, nx, nz = u0.shape[1:4]
    else:
        raise ValueError(f"Unexpected u0 shape: {tuple(u0.shape)}")

    param = sample["param"]
    param_dim = int(param.shape[-1]) if torch.is_tensor(param) else 3
    data_cfg = dict(sample.get("data_cfg", {}))
    time_points = sample.get("time_points", None)
    if torch.is_tensor(time_points) and time_points.numel() > 1:
        rollout_dt = float(time_points[1].item() - time_points[0].item())
    else:
        rollout_dt = float(data_cfg.get("T", 0.1))

    return {
        "ny": int(ny),
        "nx": int(nx),
        "nz": int(nz),
        "param_dim": int(param_dim),
        "Lx": float(data_cfg.get("Lx", 2.0 * math.pi)),
        "Lz": float(data_cfg.get("Lz", math.pi)),
        "rollout_dt": float(rollout_dt),
        "time_points": time_points,
    }


def build_training_sampler(cfg, device: torch.device) -> Init_generation:
    max_mode_y = int(getattr(cfg, "max_mode_y", getattr(cfg, "modes_y_grf", 4)))
    return Init_generation(
        ny=cfg.ny,
        nx=cfg.nx,
        nz=cfg.nz,
        device=device,
        Lx=cfg.Lx,
        Lz=cfg.Lz,
        bulk=(cfg.ubulk_min, cfg.ubulk_max),
        noise=float(getattr(cfg, "noise", 0.08)),
        num_terms=int(getattr(cfg, "num_terms", 12)),
        max_mode_x=int(getattr(cfg, "max_mode_x", 4)),
        max_mode_y=max_mode_y,
        max_mode_z=int(getattr(cfg, "max_mode_z", 4)),
        profile_kind=str(getattr(cfg, "profile_kind", "parabolic")),
    )


def sample_training_batch(cfg, sampler: Init_generation, device: torch.device) -> Dict[str, torch.Tensor]:
    u0_x, u0_y, u0_z = sampler.get_divergence_free_field(cfg.batch_size)
    u0 = torch.stack([u0_x, u0_y, u0_z], dim=-1)
    visc = sample_log_uniform_viscosity(cfg.batch_size, cfg.re_range, device=device, dtype=u0.dtype)
    param = build_param_tensor(
        visc,
        sampler.last_bulk,
        pressure_grad=cfg.pressure_grad,
        device=device,
        dtype=u0.dtype,
    )
    return {"u0": u0, "param": param}


class SamplePool:
    def __init__(self, sample_paths: Iterable[Path]) -> None:
        u0_list = []
        param_list = []
        for path in sample_paths:
            sample = load_sample_file(path, map_location="cpu")
            u0_list.append(sample["u0"].detach().cpu().float())
            param_list.append(sample["param"].detach().cpu().float())
        if not u0_list:
            raise ValueError("SamplePool requires at least one sample file.")
        self.u0 = torch.cat(u0_list, dim=0)
        self.param = torch.cat(param_list, dim=0)

    def sample_batch(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        indices = torch.randint(0, self.u0.shape[0], (batch_size,))
        return {
            "u0": self.u0[indices].to(device=device, dtype=torch.float32),
            "param": self.param[indices].to(device=device, dtype=torch.float32),
        }


class StudentWindowPool:
    def __init__(
        self,
        sample_paths: Iterable[Path],
        target_dt: float,
        rollout_steps: int = 1,
        train_time_min: float | None = None,
        train_time_max: float | None = None,
    ) -> None:
        rollout_steps = int(rollout_steps)
        if rollout_steps <= 0:
            raise ValueError("rollout_steps must be >= 1.")
        if train_time_min is not None and train_time_max is not None and float(train_time_min) > float(train_time_max):
            raise ValueError(f"train_time_min={train_time_min} must be <= train_time_max={train_time_max}.")
        self.rollout_steps = rollout_steps
        self.train_time_min = train_time_min
        self.train_time_max = train_time_max
        self.samples = []
        self.samples_by_rollout = {step: [] for step in range(1, rollout_steps + 1)}
        self.total_windows_by_rollout = {step: 0 for step in range(1, rollout_steps + 1)}
        self.total_trajectories = 0
        self.total_windows = 0
        for path in sample_paths:
            sample = load_sample_file(path, map_location="cpu")
            trajectory = sample.get("trajectory_true", None)
            time_points = sample.get("time_points", None)
            param = sample.get("param", None)
            if not torch.is_tensor(trajectory) or not torch.is_tensor(time_points) or not torch.is_tensor(param):
                raise ValueError(f"Sample {path} must contain trajectory_true, time_points, and param tensors.")

            step_gap = compute_uniform_step_gap(time_points, target_dt)
            if trajectory.shape[-2] <= step_gap:
                continue

            max_start = int(trajectory.shape[-2]) - step_gap - 1
            start_candidates = torch.arange(max_start + 1, dtype=torch.long)
            start_times = time_points.index_select(0, start_candidates).detach().cpu().float()
            if train_time_min is not None:
                start_candidates = start_candidates[start_times >= float(train_time_min) - 1.0e-6]
            if start_candidates.numel() == 0:
                continue

            start_indices_by_rollout = {}
            for active_steps in range(1, rollout_steps + 1):
                final_indices = start_candidates + active_steps * step_gap
                mask = final_indices < int(trajectory.shape[-2])
                if train_time_max is not None and mask.any():
                    final_times = time_points.index_select(0, final_indices[mask]).detach().cpu().float()
                    within_time = final_times <= float(train_time_max) + 1.0e-6
                    full_mask = torch.zeros_like(mask, dtype=torch.bool)
                    full_mask[mask] = within_time
                    mask = full_mask
                start_indices_by_rollout[active_steps] = start_candidates[mask].detach().cpu().long()

            if start_indices_by_rollout[rollout_steps].numel() == 0:
                continue

            sample_record = {
                "trajectory_true": trajectory.detach().cpu().float(),
                "param": param.detach().cpu().float(),
                "time_points": time_points.detach().cpu().float(),
                "step_gap": int(step_gap),
                "rollout_steps": rollout_steps,
                "num_traj": int(trajectory.shape[0]),
                "num_times": int(trajectory.shape[-2]),
                "start_indices": start_indices_by_rollout[rollout_steps],
                "start_indices_by_rollout": start_indices_by_rollout,
                "path": str(path),
            }
            self.samples.append(sample_record)
            self.total_trajectories += int(trajectory.shape[0])
            self.total_windows += int(trajectory.shape[0]) * int(start_indices_by_rollout[rollout_steps].numel())
            for active_steps, valid_starts in start_indices_by_rollout.items():
                if valid_starts.numel() > 0:
                    self.samples_by_rollout[active_steps].append(sample_record)
                    self.total_windows_by_rollout[active_steps] += int(trajectory.shape[0]) * int(valid_starts.numel())

        if not self.samples:
            raise ValueError("StudentWindowPool requires at least one usable sample file.")

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        rollout_steps: int | None = None,
    ) -> Dict[str, torch.Tensor]:
        active_steps = self.rollout_steps if rollout_steps is None else int(rollout_steps)
        if active_steps <= 0 or active_steps > self.rollout_steps:
            raise ValueError(f"rollout_steps={active_steps} must be in [1, {self.rollout_steps}].")
        usable_samples = self.samples_by_rollout.get(active_steps, [])
        if not usable_samples:
            raise ValueError(f"No usable training windows for rollout_steps={active_steps}.")

        u0_batch = []
        target_batch = []
        target_seq_batch = []
        param_batch = []
        for _ in range(batch_size):
            sample = usable_samples[random.randrange(len(usable_samples))]
            traj_idx = random.randrange(sample["num_traj"])
            start_pool = sample["start_indices_by_rollout"][active_steps]
            start_idx = int(start_pool[random.randrange(int(start_pool.numel()))].item())
            target_indices = [
                start_idx + sample["step_gap"] * step_idx
                for step_idx in range(1, active_steps + 1)
            ]

            trajectory = sample["trajectory_true"][traj_idx]
            u0_batch.append(trajectory[..., start_idx, :])
            target_seq = torch.stack([trajectory[..., idx, :] for idx in target_indices], dim=0)
            target_batch.append(target_seq[0])
            target_seq_batch.append(target_seq)
            param_batch.append(sample["param"][traj_idx])

        return {
            "u0": torch.stack(u0_batch, dim=0).to(device=device, dtype=torch.float32),
            "target": torch.stack(target_batch, dim=0).to(device=device, dtype=torch.float32),
            "target_seq": torch.stack(target_seq_batch, dim=0).to(device=device, dtype=torch.float32),
            "param": torch.stack(param_batch, dim=0).to(device=device, dtype=torch.float32),
        }


def to_device_case(case: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in case.items():
        if torch.is_tensor(value):
            out[key] = value.to(device=device, dtype=torch.float32 if value.is_floating_point() else value.dtype)
        else:
            out[key] = value
    return out


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
