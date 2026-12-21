from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from nse import navier_stokes_3d
from sampler import Init_generation

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_param_tensor(visc, ubulk, pressure_grad=0.0, device=None, dtype=torch.float32):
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


def sample_log_uniform_viscosity(batch_size, re_range, device=None, dtype=torch.float32):
    log_re_min = math.log10(float(re_range[0]))
    log_re_max = math.log10(float(re_range[1]))
    log_visc = -log_re_min - (log_re_max - log_re_min) * torch.rand(batch_size, device=device, dtype=dtype)
    return 10 ** log_visc


def relative_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-7) -> torch.Tensor:
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    return torch.norm(pred_flat - target_flat, dim=1) / torch.norm(target_flat, dim=1).clamp_min(eps)


def _cpu_payload(sample: Dict[str, Any]) -> Dict[str, Any]:
    payload = {}
    for key, value in sample.items():
        payload[key] = value.detach().cpu() if torch.is_tensor(value) else value
    return payload


def generate_supervised_sample(cfg) -> Dict[str, Any]:
    setup_seed(cfg.seed)
    device = cfg.device
    batch_size = max(1, int(getattr(cfg, "batch_size", 1)))

    sampler = Init_generation(
        ny=cfg.ny,
        nx=cfg.nx,
        nz=cfg.nz,
        device=device,
        Lx=cfg.Lx,
        Lz=cfg.Lz,
        bulk=cfg.ubulk,
        noise=cfg.noise,
        num_terms=cfg.num_terms,
        max_mode_x=cfg.max_mode_x,
        max_mode_y=cfg.max_mode_y,
        max_mode_z=cfg.max_mode_z,
        profile_kind=cfg.profile_kind,
    )

    u0_chunks = []
    traj_chunks = []
    uT_chunks = []
    visc_chunks = []
    ubulk_chunks = []
    time_points = None

    num_done = 0
    while num_done < cfg.N:
        current_batch = min(batch_size, cfg.N - num_done)
        u0_x, u0_y, u0_z = sampler.get_divergence_free_field(current_batch)
        visc = sample_log_uniform_viscosity(current_batch, cfg.re, device=device, dtype=u0_x.dtype)
        sol_x, sol_y, sol_z, sol_t = navier_stokes_3d(
            u0_x,
            u0_y,
            u0_z,
            visc,
            cfg.T,
            cfg.dt,
            cfg.record_steps,
            pressure_grad=cfg.pressure_grad,
            Lx=cfg.Lx,
            Lz=cfg.Lz,
        )

        u0 = torch.stack([u0_x, u0_y, u0_z], dim=-1)
        traj = torch.stack([sol_x, sol_y, sol_z], dim=-1)
        uT = traj[..., -1, :]

        u0_chunks.append(u0.detach().cpu())
        traj_chunks.append(traj.detach().cpu())
        uT_chunks.append(uT.detach().cpu())
        visc_chunks.append(visc.detach().cpu())
        ubulk_chunks.append(sampler.last_bulk.detach().cpu())
        time_points = torch.cat([torch.zeros(1, device=sol_t.device, dtype=sol_t.dtype), sol_t]).detach().cpu()

        num_done += current_batch
        print(f"generated {num_done}/{cfg.N} trajectories", flush=True)

    u0 = torch.cat(u0_chunks, dim=0)
    traj = torch.cat(traj_chunks, dim=0)
    uT = torch.cat(uT_chunks, dim=0)
    visc = torch.cat(visc_chunks, dim=0)
    ubulk = torch.cat(ubulk_chunks, dim=0)
    param = build_param_tensor(
        visc,
        ubulk,
        pressure_grad=cfg.pressure_grad,
        device="cpu",
        dtype=u0.dtype,
    )
    data_cfg = {
        "Lx": float(cfg.Lx),
        "Lz": float(cfg.Lz),
        "pressure_grad": float(cfg.pressure_grad),
        "record_ratio": float(cfg.record_steps / max(cfg.T, 1.0e-8)),
        "re": [float(cfg.re[0]), float(cfg.re[1])],
        "ubulk": [float(cfg.ubulk[0]), float(cfg.ubulk[1])],
        "noise": float(cfg.noise),
        "num_terms": int(cfg.num_terms),
        "max_mode_x": int(cfg.max_mode_x),
        "max_mode_y": int(cfg.max_mode_y),
        "max_mode_z": int(cfg.max_mode_z),
        "profile_kind": cfg.profile_kind,
        "dt": float(cfg.dt),
        "T": float(cfg.T),
        "record_steps": int(cfg.record_steps),
        "N": int(cfg.N),
    }
    sample = {
        "u0": u0,
        "uT": uT,
        "trajectory_true": torch.cat([u0.unsqueeze(-2), traj], dim=-2),
        "time_points": time_points,
        "param": param,
        "data_cfg": data_cfg,
        "identity_err": float(relative_l2(u0, uT).mean().item()),
        "visc": visc,
        "ubulk_sample": ubulk,
    }
    return sample


def save_supervised_sample(sample: Dict[str, Any], cfg) -> Path:
    dataset_dir = ensure_dir(Path(cfg.dataset_dir) if cfg.dataset_dir else DEFAULT_OUTPUT_ROOT / "dataset")
    log_dir = ensure_dir(Path(cfg.log_dir) if cfg.log_dir else DEFAULT_OUTPUT_ROOT / "log")

    sample_path = dataset_dir / f"sample_{cfg.name}.pt"
    cfg_path = log_dir / f"cfg_{cfg.name}.txt"
    summary_path = log_dir / f"summary_{cfg.name}.txt"

    torch.save({"sample": _cpu_payload(sample), "config": dict(vars(cfg))}, sample_path)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(vars(cfg), f, indent=2)

    summary = {
        "sample_path": str(sample_path.resolve()),
        "u0_shape": list(sample["u0"].shape),
        "trajectory_true_shape": list(sample["trajectory_true"].shape),
        "param_shape": list(sample["param"].shape),
        "identity_err": sample["identity_err"],
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return sample_path
