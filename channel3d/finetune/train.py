from __future__ import annotations

import copy
import csv
import importlib.util
import math
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.checkpoint import checkpoint

THIS_DIR = Path(__file__).resolve().parent


def _load_local_module(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, THIS_DIR / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load local module {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    from .model import ChannelFFNOStudent, ChannelFFNOTeacher
    from .tools import (
        StudentWindowPool,
        build_training_sampler,
        field_correlation,
        relative_l2,
        sample_training_batch,
        save_json,
    )
except ImportError:
    _model_mod = _load_local_module("channel3dv5_pretrain_student_model", "model.py")
    _tools_mod = _load_local_module("channel3dv5_pretrain_student_tools", "tools.py")

    ChannelFFNOStudent = _model_mod.ChannelFFNOStudent
    ChannelFFNOTeacher = _model_mod.ChannelFFNOTeacher
    StudentWindowPool = _tools_mod.StudentWindowPool
    build_training_sampler = _tools_mod.build_training_sampler
    field_correlation = _tools_mod.field_correlation
    relative_l2 = _tools_mod.relative_l2
    sample_training_batch = _tools_mod.sample_training_batch
    save_json = _tools_mod.save_json


def _obs_gap_substeps(obs_gap: float, rollout_dt: float) -> int:
    if obs_gap <= 0.0:
        raise ValueError(f"Observed time gap must be positive, got {obs_gap}")
    ratio = obs_gap / max(rollout_dt, 1.0e-12)
    rounded = int(round(ratio))
    if rounded <= 0 or not math.isclose(rounded * rollout_dt, obs_gap, rel_tol=0.0, abs_tol=1.0e-6):
        raise ValueError(
            f"Observation gap {obs_gap} is not an integer multiple of rollout_dt={rollout_dt}. "
            f"Please align the dataset save interval and the student rollout interval."
        )
    return rounded


def _parse_rollout_schedule(text: str) -> list[tuple[int, int]]:
    text = (text or "").strip()
    if not text:
        return []
    items = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        start_str, steps_str = chunk.split(":", 1)
        items.append((int(start_str.strip()), int(steps_str.strip())))
    items.sort(key=lambda x: x[0])
    return items


def _active_rollout_steps(
    step: int,
    max_rollout_steps: int,
    *,
    rollout_schedule: list[tuple[int, int]],
    rollout_steps_min: int,
    randomize_rollout_steps: bool,
) -> int:
    active = int(max_rollout_steps)
    if rollout_schedule:
        for start_step, scheduled_steps in rollout_schedule:
            if step >= start_step:
                active = int(scheduled_steps)
            else:
                break
    active = max(1, min(int(max_rollout_steps), int(active)))
    min_steps = max(1, min(int(rollout_steps_min), active))
    if randomize_rollout_steps and active > min_steps:
        active = int(torch.randint(min_steps, active + 1, (1,)).item())
    return active


def _step_weights(num_steps: int, power: float, device: torch.device) -> torch.Tensor:
    weights = torch.arange(1, num_steps + 1, device=device, dtype=torch.float32)
    if power != 0.0:
        weights = weights.pow(power)
    return weights / weights.mean().clamp_min(1.0e-12)


_COMPONENT_NAMES = ("u", "v", "w")


def _component_weights(cfg, device: torch.device) -> torch.Tensor:
    raw = getattr(cfg, "component_loss_weights", [1.0, 1.0, 1.0])
    if isinstance(raw, str):
        raw = [float(x.strip()) for x in raw.replace("[", "").replace("]", "").split(",") if x.strip()]
    if len(raw) != 3:
        raise ValueError(f"component_loss_weights must contain exactly three entries, got {raw}")
    weights = torch.as_tensor(raw, dtype=torch.float32, device=device)
    if torch.any(weights < 0) or float(weights.sum().item()) <= 0.0:
        raise ValueError(f"component_loss_weights must be non-negative with positive sum, got {raw}")
    return weights


def _component_relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [relative_l2(pred[..., comp].float(), target[..., comp].float()) for comp in range(3)],
        dim=-1,
    )


def _component_field_correlation(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [field_correlation(pred[..., comp].float(), target[..., comp].float()) for comp in range(3)],
        dim=-1,
    )


def _component_balanced_step_loss(
    pred_seq: torch.Tensor,
    target_seq: torch.Tensor,
    cfg,
    *,
    base_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return per-step loss [B, S] plus diagnostics for [u, v, w]."""
    diff = pred_seq - target_seq
    eps = float(getattr(cfg, "component_loss_eps", 1.0e-12))
    spatial_dims = tuple(range(2, diff.ndim - 1))
    all_dims = tuple(range(2, diff.ndim))
    comp_rmse = torch.sqrt(diff.square().mean(dim=spatial_dims) + eps)
    target_scale = torch.sqrt(target_seq.square().mean(dim=spatial_dims) + eps)
    scale_floor = float(getattr(cfg, "component_loss_scale_floor", 1.0e-3))
    comp_rel = comp_rmse / target_scale.clamp_min(scale_floor)
    mode = str(getattr(cfg, "loss_mode", "component_rel_rmse"))
    if mode == "component_delta_rel_rmse":
        if base_state is None:
            raise ValueError("component_delta_rel_rmse requires base_state.")
        base = base_state.unsqueeze(1)
        first_delta = target_seq[:, :1] - base
        if target_seq.shape[1] > 1:
            later_delta = target_seq[:, 1:] - target_seq[:, :-1]
            target_delta = torch.cat([first_delta, later_delta], dim=1)
        else:
            target_delta = first_delta
        delta_scale = torch.sqrt(target_delta.square().mean(dim=spatial_dims) + eps)
        delta_scale_floor = float(
            getattr(
                cfg,
                "component_delta_loss_scale_floor",
                getattr(cfg, "component_loss_scale_floor", 1.0e-3),
            )
        )
        comp_rel = comp_rmse / delta_scale.clamp_min(delta_scale_floor)

    if mode == "global_rmse":
        per_step_loss = torch.sqrt(diff.square().mean(dim=all_dims) + eps)
        comp_loss = comp_rel
    elif mode == "component_rmse":
        weights = _component_weights(cfg, pred_seq.device).view(1, 1, 3)
        comp_loss = comp_rmse
        per_step_loss = (comp_loss * weights).sum(dim=-1) / weights.sum().clamp_min(1.0e-12)
    elif mode == "component_rel_rmse":
        weights = _component_weights(cfg, pred_seq.device).view(1, 1, 3)
        comp_loss = comp_rel
        per_step_loss = (comp_loss * weights).sum(dim=-1) / weights.sum().clamp_min(1.0e-12)
    elif mode == "component_delta_rel_rmse":
        weights = _component_weights(cfg, pred_seq.device).view(1, 1, 3)
        comp_loss = comp_rel
        per_step_loss = (comp_loss * weights).sum(dim=-1) / weights.sum().clamp_min(1.0e-12)
    else:
        raise ValueError(f"Unknown loss_mode={mode!r}")

    return per_step_loss, {
        "comp_rmse": comp_rmse.detach(),
        "comp_rel": comp_rel.detach(),
        "comp_loss": comp_loss.detach(),
    }


def _weighted_component_mean(values: torch.Tensor, step_weights: torch.Tensor | None = None) -> torch.Tensor:
    # values shape [B, S, 3]. Average batch first, then optionally weight rollout steps.
    step_vals = values.mean(dim=0)
    if step_weights is None:
        return step_vals.mean(dim=0)
    weights = step_weights.to(device=values.device, dtype=values.dtype)
    return (step_vals * weights.view(-1, 1)).sum(dim=0) / weights.sum().clamp_min(1.0e-12)


def _format_component_values(prefix: str, values: torch.Tensor | None) -> str:
    if values is None:
        return ""
    vals = values.detach().float().cpu().tolist()
    return " ".join(f"{prefix}_{name}={float(vals[idx]):.6e}" for idx, name in enumerate(_COMPONENT_NAMES))


def rollout_teacher(
    teacher: ChannelFFNOTeacher,
    u0: torch.Tensor,
    param: torch.Tensor,
    teacher_steps_per_student: int,
) -> torch.Tensor:
    current = u0
    for _ in range(teacher_steps_per_student):
        current = teacher(current, param, inference=True)
    return current


def evaluate_case(
    cfg,
    model: ChannelFFNOStudent,
    case: Dict[str, Any],
    *,
    device: torch.device,
) -> Dict[str, float]:
    eval_model = copy.deepcopy(model).to(device)
    eval_model.eval()

    with torch.no_grad():
        raw_time_points = case["time_points"].to(device=device, dtype=torch.float32)
        eval_time_min = getattr(cfg, "eval_time_min", None)
        eval_time_max = getattr(cfg, "eval_time_max", None)
        eval_indices = torch.arange(raw_time_points.numel(), device=device)
        if eval_time_min is not None:
            eval_indices = eval_indices[raw_time_points.index_select(0, eval_indices) >= float(eval_time_min) - 1.0e-6]
        if eval_time_max is not None:
            eval_indices = eval_indices[raw_time_points.index_select(0, eval_indices) <= float(eval_time_max) + 1.0e-6]
        if eval_indices.numel() < 2:
            raise ValueError(
                f"Evaluation window [{eval_time_min}, {eval_time_max}] leaves fewer than two time points."
            )
        time_points = raw_time_points.index_select(0, eval_indices)
        num_traj = int(case["u0"].shape[0])
        eval_batch_size = max(1, int(getattr(cfg, "eval_batch_size", 1)))

        final_vals = []
        mean_vals = []
        first_vals = []
        term_vals = []
        final_corr_vals = []
        mean_corr_vals = []
        first_corr_vals = []
        per_time_vals = []
        per_time_corr_vals = []
        final_comp_vals = []
        mean_comp_vals = []
        first_comp_vals = []
        final_comp_corr_vals = []
        mean_comp_corr_vals = []
        first_comp_corr_vals = []
        per_time_comp_vals = []
        per_time_comp_corr_vals = []

        for start in range(0, num_traj, eval_batch_size):
            end = min(start + eval_batch_size, num_traj)
            param = case["param"][start:end].to(device=device, dtype=torch.float32)
            raw_target = case["trajectory_true"][start:end].to(device=device, dtype=torch.float32)
            target = raw_target.index_select(-2, eval_indices)
            u0 = target[..., 0, :].contiguous()

            current = u0
            pred_states = [current]
            for idx in range(1, time_points.numel()):
                gap = float((time_points[idx] - time_points[idx - 1]).item())
                n_substeps = _obs_gap_substeps(gap, cfg.rollout_dt)
                for _ in range(n_substeps):
                    current = eval_model(current, param, inference=True)
                pred_states.append(current)

            pred = torch.stack(pred_states, dim=-2)
            errs = []
            corrs = []
            comp_errs = []
            comp_corrs = []
            for t_idx in range(target.shape[-2]):
                pred_t = pred[..., t_idx, :].float()
                target_t = target[..., t_idx, :].float()
                errs.append(relative_l2(pred_t, target_t))
                corrs.append(field_correlation(pred_t, target_t))
                comp_errs.append(_component_relative_l2(pred_t, target_t))
                comp_corrs.append(_component_field_correlation(pred_t, target_t))
            err_t = torch.stack(errs, dim=1)
            corr_t = torch.stack(corrs, dim=1)
            comp_err_t = torch.stack(comp_errs, dim=1)
            comp_corr_t = torch.stack(comp_corrs, dim=1)

            final_vals.append(err_t[:, -1].detach().cpu())
            mean_vals.append((err_t[:, 1:].mean(dim=1) if err_t.shape[1] > 1 else err_t[:, -1]).detach().cpu())
            first_vals.append((err_t[:, 1] if err_t.shape[1] > 1 else err_t[:, -1]).detach().cpu())
            final_corr_vals.append(corr_t[:, -1].detach().cpu())
            mean_corr_vals.append((corr_t[:, 1:].mean(dim=1) if corr_t.shape[1] > 1 else corr_t[:, -1]).detach().cpu())
            first_corr_vals.append((corr_t[:, 1] if corr_t.shape[1] > 1 else corr_t[:, -1]).detach().cpu())
            per_time_vals.append(err_t.detach().cpu())
            per_time_corr_vals.append(corr_t.detach().cpu())
            final_comp_vals.append(comp_err_t[:, -1].detach().cpu())
            mean_comp_vals.append(
                (comp_err_t[:, 1:].mean(dim=1) if comp_err_t.shape[1] > 1 else comp_err_t[:, -1]).detach().cpu()
            )
            first_comp_vals.append(
                (comp_err_t[:, 1] if comp_err_t.shape[1] > 1 else comp_err_t[:, -1]).detach().cpu()
            )
            final_comp_corr_vals.append(comp_corr_t[:, -1].detach().cpu())
            mean_comp_corr_vals.append(
                (comp_corr_t[:, 1:].mean(dim=1) if comp_corr_t.shape[1] > 1 else comp_corr_t[:, -1]).detach().cpu()
            )
            first_comp_corr_vals.append(
                (comp_corr_t[:, 1] if comp_corr_t.shape[1] > 1 else comp_corr_t[:, -1]).detach().cpu()
            )
            per_time_comp_vals.append(comp_err_t.detach().cpu())
            per_time_comp_corr_vals.append(comp_corr_t.detach().cpu())

            if "uT" in case and torch.is_tensor(case["uT"]):
                if int(eval_indices[-1].item()) == int(raw_time_points.numel() - 1):
                    uT = case["uT"][start:end].to(device=device, dtype=torch.float32)
                else:
                    uT = target[..., -1, :]
                term_vals.append(relative_l2(pred[..., -1, :].float(), uT.float()).detach().cpu())

        final_err = float(torch.cat(final_vals).mean().item())
        mean_rollout_err = float(torch.cat(mean_vals).mean().item())
        first_step_err = float(torch.cat(first_vals).mean().item())
        final_corr = float(torch.cat(final_corr_vals).mean().item())
        mean_rollout_corr = float(torch.cat(mean_corr_vals).mean().item())
        first_step_corr = float(torch.cat(first_corr_vals).mean().item())
        final_comp = torch.cat(final_comp_vals, dim=0).mean(dim=0)
        mean_comp = torch.cat(mean_comp_vals, dim=0).mean(dim=0)
        first_comp = torch.cat(first_comp_vals, dim=0).mean(dim=0)
        final_comp_corr = torch.cat(final_comp_corr_vals, dim=0).mean(dim=0)
        mean_comp_corr = torch.cat(mean_comp_corr_vals, dim=0).mean(dim=0)
        first_comp_corr = torch.cat(first_comp_corr_vals, dim=0).mean(dim=0)
        per_time_comp = torch.cat(per_time_comp_vals, dim=0).mean(dim=0)
        per_time_comp_corr = torch.cat(per_time_comp_corr_vals, dim=0).mean(dim=0)

        out = {
            "final_err": final_err,
            "mean_rollout_err": mean_rollout_err,
            "first_step_err": first_step_err,
            "final_corr": final_corr,
            "mean_rollout_corr": mean_rollout_corr,
            "first_step_corr": first_step_corr,
            "num_traj": num_traj,
            "num_times": int(time_points.numel()),
            "eval_time_min": float(time_points[0].item()),
            "eval_time_max": float(time_points[-1].item()),
            "eval_start_index": int(eval_indices[0].item()),
            "eval_end_index": int(eval_indices[-1].item()),
            "time_points": [float(x) for x in time_points.detach().cpu().tolist()],
            "per_time_rel_err": [float(x) for x in torch.cat(per_time_vals, dim=0).mean(dim=0).tolist()],
            "per_time_corr": [float(x) for x in torch.cat(per_time_corr_vals, dim=0).mean(dim=0).tolist()],
        }
        for comp_idx, comp_name in enumerate(_COMPONENT_NAMES):
            out[f"final_err_{comp_name}"] = float(final_comp[comp_idx].item())
            out[f"mean_rollout_err_{comp_name}"] = float(mean_comp[comp_idx].item())
            out[f"first_step_err_{comp_name}"] = float(first_comp[comp_idx].item())
            out[f"final_corr_{comp_name}"] = float(final_comp_corr[comp_idx].item())
            out[f"mean_rollout_corr_{comp_name}"] = float(mean_comp_corr[comp_idx].item())
            out[f"first_step_corr_{comp_name}"] = float(first_comp_corr[comp_idx].item())
            out[f"per_time_rel_err_{comp_name}"] = [
                float(x) for x in per_time_comp[:, comp_idx].detach().cpu().tolist()
            ]
            out[f"per_time_corr_{comp_name}"] = [
                float(x) for x in per_time_comp_corr[:, comp_idx].detach().cpu().tolist()
            ]

        if term_vals:
            out["terminal_err_from_uT"] = float(torch.cat(term_vals).mean().item())

    del eval_model
    return out


def _print_eval_timeseries(split: str, metrics: Dict[str, Any]) -> None:
    time_points = metrics.get("time_points", [])
    per_time = metrics.get("per_time_rel_err", [])
    per_time_corr = metrics.get("per_time_corr", [])
    if not time_points or not per_time:
        return
    print(f"{split} relative error / correlation by time step:", flush=True)
    for idx, (time_value, err_value) in enumerate(zip(time_points, per_time)):
        corr_value = float("nan")
        if idx < len(per_time_corr):
            corr_value = float(per_time_corr[idx])
        comp_parts = []
        for comp_name in _COMPONENT_NAMES:
            comp_err = metrics.get(f"per_time_rel_err_{comp_name}", [])
            comp_corr = metrics.get(f"per_time_corr_{comp_name}", [])
            if idx < len(comp_err):
                text = f"{comp_name}_rel={float(comp_err[idx]):.6e}"
                if idx < len(comp_corr):
                    text += f" {comp_name}_corr={float(comp_corr[idx]):.6f}"
                comp_parts.append(text)
        comp_text = (" " + " ".join(comp_parts)) if comp_parts else ""
        print(
            f"  {split} step={idx:03d} t={float(time_value):.6f} "
            f"rel_err={float(err_value):.6e} corr={corr_value:.6f}{comp_text}",
            flush=True,
        )


def _format_eval_component_summary(metrics: Dict[str, Any]) -> str:
    rel_parts = [
        f"{name}={float(metrics.get(f'final_err_{name}', float('nan'))):.6e}" for name in _COMPONENT_NAMES
    ]
    corr_parts = [
        f"{name}={float(metrics.get(f'final_corr_{name}', float('nan'))):.6f}" for name in _COMPONENT_NAMES
    ]
    return f"comp_final_rel[{','.join(rel_parts)}] comp_final_corr[{','.join(corr_parts)}]"


def _component_mean_final_err(metrics: Dict[str, Any]) -> float:
    vals = [float(metrics[f"final_err_{name}"]) for name in _COMPONENT_NAMES if f"final_err_{name}" in metrics]
    if len(vals) != 3:
        return float(metrics["final_err"])
    return sum(vals) / 3.0


def _write_history_header(path: Path) -> None:
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iter",
                "train_loss",
                "train_rel",
                "train_rel_u",
                "train_rel_v",
                "train_rel_w",
                "train_rmse_u",
                "train_rmse_v",
                "train_rmse_w",
                "teacher_rel",
                "teacher_rmse",
                "rollout_steps",
                "repeat_updates",
                "lr",
                "val_final_err",
                "val_mean_rollout_err",
                "val_final_corr",
                "val_mean_rollout_corr",
                "val_final_err_u",
                "val_final_err_v",
                "val_final_err_w",
                "val_final_corr_u",
                "val_final_corr_v",
                "val_final_corr_w",
                "test_final_err",
                "test_mean_rollout_err",
                "test_final_corr",
                "test_mean_rollout_corr",
                "test_final_err_u",
                "test_final_err_v",
                "test_final_err_w",
                "test_final_corr_u",
                "test_final_corr_v",
                "test_final_corr_w",
            ]
        )


def _append_history(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                row.get("iter", ""),
                row.get("train_loss", ""),
                row.get("train_rel", ""),
                row.get("train_rel_u", ""),
                row.get("train_rel_v", ""),
                row.get("train_rel_w", ""),
                row.get("train_rmse_u", ""),
                row.get("train_rmse_v", ""),
                row.get("train_rmse_w", ""),
                row.get("teacher_rel", ""),
                row.get("teacher_rmse", ""),
                row.get("rollout_steps", ""),
                row.get("repeat_updates", ""),
                row.get("lr", ""),
                row.get("val_final_err", ""),
                row.get("val_mean_rollout_err", ""),
                row.get("val_final_corr", ""),
                row.get("val_mean_rollout_corr", ""),
                row.get("val_final_err_u", ""),
                row.get("val_final_err_v", ""),
                row.get("val_final_err_w", ""),
                row.get("val_final_corr_u", ""),
                row.get("val_final_corr_v", ""),
                row.get("val_final_corr_w", ""),
                row.get("test_final_err", ""),
                row.get("test_mean_rollout_err", ""),
                row.get("test_final_corr", ""),
                row.get("test_mean_rollout_corr", ""),
                row.get("test_final_err_u", ""),
                row.get("test_final_err_v", ""),
                row.get("test_final_err_w", ""),
                row.get("test_final_corr_u", ""),
                row.get("test_final_corr_v", ""),
                row.get("test_final_corr_w", ""),
            ]
        )


def _save_checkpoint(path: Path, model: ChannelFFNOStudent, payload: Dict[str, Any]) -> None:
    ckpt = dict(payload)
    ckpt["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt, path)


def train(
    cfg,
    teacher_model: ChannelFFNOTeacher,
    student_model: ChannelFFNOStudent,
    artifacts: Dict[str, Path],
    eval_cases: Dict[str, Dict[str, Any]],
) -> None:
    device = torch.device(cfg.device)
    device_eval = torch.device(cfg.device_test)

    if cfg.train_mode == "dataset":
        teacher_model = teacher_model.cpu()
    else:
        teacher_model = teacher_model.to(device)
        teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad_(False)

    student_model = student_model.to(device)
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.lr,
        total_steps=cfg.num_iterations + 1,
        pct_start=cfg.pct_start,
        anneal_strategy="cos",
        cycle_momentum=False,
        div_factor=cfg.div_factor,
        final_div_factor=cfg.final_div_factor,
    )

    if cfg.train_mode == "dataset":
        if not cfg.train_sample_paths:
            raise ValueError("train_mode='dataset' requires train_sample_paths.")
        train_source = StudentWindowPool(
            [Path(p) for p in cfg.train_sample_paths],
            target_dt=cfg.rollout_dt,
            rollout_steps=int(getattr(cfg, "train_rollout_steps", 1)),
            train_time_min=getattr(cfg, "train_time_min", None),
            train_time_max=getattr(cfg, "train_time_max", None),
        )
        print(
            "dataset_window_pool "
            f"total_trajectories={train_source.total_trajectories} "
            f"total_windows={getattr(train_source, 'total_windows', -1)} "
            f"windows_by_rollout={getattr(train_source, 'total_windows_by_rollout', {})} "
            f"train_time_min={getattr(cfg, 'train_time_min', None)} "
            f"train_time_max={getattr(cfg, 'train_time_max', None)} "
            f"rollout_steps={int(getattr(cfg, 'train_rollout_steps', 1))} "
            f"rollout_dt={float(cfg.rollout_dt):.6f}",
            flush=True,
        )
    else:
        train_source = build_training_sampler(cfg, device)

    _write_history_header(artifacts["history_csv"])

    best_metric = float("inf")
    best_payload: Dict[str, Any] = {}
    rollout_schedule = _parse_rollout_schedule(getattr(cfg, "rollout_schedule", ""))

    if eval_cases:
        initial_eval: Dict[str, Dict[str, float]] = {}
        for name, case in eval_cases.items():
            initial_eval[name] = evaluate_case(cfg, student_model, case, device=device_eval)
        print(
            "initial_eval "
            + " ".join(
                [
                    f"{name}_final={metrics['final_err']:.6e} "
                    f"{name}_mean={metrics['mean_rollout_err']:.6e} "
                    f"{name}_final_corr={metrics.get('final_corr', float('nan')):.6f} "
                    f"{name}_mean_corr={metrics.get('mean_rollout_corr', float('nan')):.6f} "
                    f"{name}_{_format_eval_component_summary(metrics)}"
                    for name, metrics in initial_eval.items()
                ]
            ),
            flush=True,
        )
        for name, metrics in initial_eval.items():
            _print_eval_timeseries(f"initial_{name}", metrics)
        save_json(artifacts["log_dir"] / "initial_eval.json", initial_eval)

    for step in range(cfg.num_iterations + 1):
        student_model.train()
        if cfg.train_mode == "dataset":
            repeat_updates = max(1, int(getattr(cfg, "repeat_updates", 1)))
            max_rollout_steps = int(getattr(train_source, "rollout_steps", getattr(cfg, "train_rollout_steps", 1)))
            rollout_steps = _active_rollout_steps(
                step,
                max_rollout_steps,
                rollout_schedule=rollout_schedule,
                rollout_steps_min=int(getattr(cfg, "rollout_steps_min", 1)),
                randomize_rollout_steps=bool(getattr(cfg, "randomize_rollout_steps", False)),
            )
            batch = train_source.sample_batch(cfg.batch_size, device, rollout_steps=rollout_steps)

            u0 = batch["u0"]
            param = batch["param"]
            target_seq_all = batch.get("target_seq", batch["target"].unsqueeze(1))
            target_seq = target_seq_all[:, :rollout_steps]

            last_loss = None
            last_train_rel = None
            last_rmse = None
            last_comp_rel = None
            last_comp_rmse = None
            use_activation_checkpoint = bool(getattr(cfg, "activation_checkpoint", False))
            for _ in range(repeat_updates):
                current = u0
                pred_seq = []
                for _step_idx in range(rollout_steps):
                    if use_activation_checkpoint:
                        current = checkpoint(
                            lambda state, cond: student_model(state, cond, inference=True),
                            current,
                            param,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    else:
                        current = student_model(current, param, inference=True)
                    pred_seq.append(current)
                pred_seq = torch.stack(pred_seq, dim=1)

                diff = pred_seq - target_seq
                per_step_loss, comp_diag = _component_balanced_step_loss(
                    pred_seq,
                    target_seq,
                    cfg,
                    base_state=u0,
                )
                weights = _step_weights(rollout_steps, float(getattr(cfg, "loss_step_power", 0.0)), device)
                loss = (per_step_loss * weights.view(1, rollout_steps)).mean()
                per_step_rel = torch.stack(
                    [
                        relative_l2(pred_seq[:, idx].float(), target_seq[:, idx].float()).mean()
                        for idx in range(rollout_steps)
                    ],
                    dim=0,
                )
                train_rel = (per_step_rel * weights).sum() / weights.sum().clamp_min(1.0e-12)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip is not None and cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(student_model.parameters(), cfg.grad_clip)
                optimizer.step()

                last_loss = loss
                last_train_rel = train_rel
                last_rmse = torch.sqrt(torch.mean(diff.square()) + 1.0e-12)
                last_comp_rel = _weighted_component_mean(comp_diag["comp_rel"], weights)
                last_comp_rmse = _weighted_component_mean(comp_diag["comp_rmse"], weights)

            loss = last_loss
            train_rel = last_train_rel
            teacher_rel = last_train_rel
            rmse = last_rmse
        else:
            sampled = sample_training_batch(cfg, train_source, device)
            with torch.no_grad():
                target = rollout_teacher(
                    teacher_model,
                    sampled["u0"],
                    sampled["param"],
                    cfg.teacher_steps_per_student,
                )
            batch = {
                "u0": sampled["u0"],
                "param": sampled["param"],
                "target": target.detach(),
            }

            u0 = batch["u0"]
            param = batch["param"]
            target = batch["target"]
            repeat_updates = max(1, int(getattr(cfg, "repeat_updates", 1)))
            rollout_steps = 1
            max_rollout_steps = 1
            last_loss = None
            last_teacher_rel = None
            last_rmse = None
            last_comp_rel = None
            last_comp_rmse = None
            for _ in range(repeat_updates):
                pred = student_model(u0, param, inference=True)
                diff = pred - target
                rmse = torch.sqrt(torch.mean(diff.square()) + 1.0e-12)
                teacher_rel = relative_l2(pred.float(), target.float()).mean()
                per_step_loss, comp_diag = _component_balanced_step_loss(
                    pred.unsqueeze(1),
                    target.unsqueeze(1),
                    cfg,
                    base_state=u0,
                )
                loss = per_step_loss.mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip is not None and cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(student_model.parameters(), cfg.grad_clip)
                optimizer.step()

                last_loss = loss
                last_teacher_rel = teacher_rel
                last_rmse = rmse
                last_comp_rel = _weighted_component_mean(comp_diag["comp_rel"], None)
                last_comp_rmse = _weighted_component_mean(comp_diag["comp_rmse"], None)

            loss = last_loss
            train_rel = last_teacher_rel
            teacher_rel = last_teacher_rel
            rmse = last_rmse

        scheduler.step()

        lr_now = float(optimizer.param_groups[0]["lr"])
        if step % cfg.log_every == 0 or step == cfg.num_iterations:
            comp_rel_text = _format_component_values("train_rel", last_comp_rel)
            comp_rmse_text = _format_component_values("train_rmse", last_comp_rmse)
            comp_text = " ".join(x for x in [comp_rel_text, comp_rmse_text] if x)
            comp_text = f" {comp_text}" if comp_text else ""
            if cfg.train_mode == "dataset":
                print(
                    f"iter={step:05d} loss={float(loss.item()):.6e} "
                    f"train_rel={float(train_rel.item()):.6e} "
                    f"loss_mode={getattr(cfg, 'loss_mode', 'component_rel_rmse')} "
                    f"rollout_steps={rollout_steps}/{max_rollout_steps} "
                    f"repeat_updates={repeat_updates} "
                    f"lr={lr_now:.3e}{comp_text}",
                    flush=True,
                )
            else:
                print(
                    f"iter={step:05d} loss={float(loss.item()):.6e} "
                    f"teacher_rel={float(teacher_rel.item()):.6e} "
                    f"teacher_rmse={float(rmse.item()):.6e} "
                    f"loss_mode={getattr(cfg, 'loss_mode', 'component_rel_rmse')} "
                    f"repeat_updates={repeat_updates} "
                    f"lr={lr_now:.3e}{comp_text}",
                    flush=True,
                )

        row = {
            "iter": step,
            "train_loss": float(loss.item()),
            "train_rel": float(train_rel.item()),
            "teacher_rel": float(teacher_rel.item()),
            "teacher_rmse": float(rmse.item()),
            "rollout_steps": rollout_steps,
            "repeat_updates": repeat_updates,
            "lr": lr_now,
        }
        if last_comp_rel is not None:
            for comp_idx, comp_name in enumerate(_COMPONENT_NAMES):
                row[f"train_rel_{comp_name}"] = float(last_comp_rel[comp_idx].item())
        if last_comp_rmse is not None:
            for comp_idx, comp_name in enumerate(_COMPONENT_NAMES):
                row[f"train_rmse_{comp_name}"] = float(last_comp_rmse[comp_idx].item())

        should_eval = ((step > 0) and (step % cfg.eval_every == 0)) or (step == cfg.num_iterations)
        if should_eval:
            eval_results: Dict[str, Dict[str, float]] = {}
            if "val" in eval_cases:
                eval_results["val"] = evaluate_case(cfg, student_model, eval_cases["val"], device=device_eval)
                row["val_final_err"] = eval_results["val"]["final_err"]
                row["val_mean_rollout_err"] = eval_results["val"]["mean_rollout_err"]
                row["val_final_corr"] = eval_results["val"]["final_corr"]
                row["val_mean_rollout_corr"] = eval_results["val"]["mean_rollout_corr"]
                for comp_name in _COMPONENT_NAMES:
                    row[f"val_final_err_{comp_name}"] = eval_results["val"].get(f"final_err_{comp_name}", "")
                    row[f"val_final_corr_{comp_name}"] = eval_results["val"].get(f"final_corr_{comp_name}", "")
            if "test" in eval_cases:
                eval_results["test"] = evaluate_case(cfg, student_model, eval_cases["test"], device=device_eval)
                row["test_final_err"] = eval_results["test"]["final_err"]
                row["test_mean_rollout_err"] = eval_results["test"]["mean_rollout_err"]
                row["test_final_corr"] = eval_results["test"]["final_corr"]
                row["test_mean_rollout_corr"] = eval_results["test"]["mean_rollout_corr"]
                for comp_name in _COMPONENT_NAMES:
                    row[f"test_final_err_{comp_name}"] = eval_results["test"].get(f"final_err_{comp_name}", "")
                    row[f"test_final_corr_{comp_name}"] = eval_results["test"].get(f"final_corr_{comp_name}", "")

            if "val" in eval_results:
                monitor_metrics = eval_results["val"]
                monitor_split = "val"
            elif "test" in eval_results:
                monitor_metrics = eval_results["test"]
                monitor_split = "test"
            else:
                monitor_metrics = {}
                monitor_split = "train"
                monitor = float(loss.item())
            if monitor_metrics:
                if getattr(cfg, "monitor_metric", "component_mean_final_err") == "component_mean_final_err":
                    monitor = _component_mean_final_err(monitor_metrics)
                    monitor_name = f"{monitor_split}_component_mean_final_err"
                else:
                    monitor = float(monitor_metrics["final_err"])
                    monitor_name = f"{monitor_split}_final_err"
            else:
                monitor_name = "train_loss"

            print(
                "eval "
                + " ".join(
                    [
                        f"{name}_final={metrics['final_err']:.6e} "
                        f"{name}_mean={metrics['mean_rollout_err']:.6e} "
                        f"{name}_final_corr={metrics.get('final_corr', float('nan')):.6f} "
                        f"{name}_mean_corr={metrics.get('mean_rollout_corr', float('nan')):.6f} "
                        f"{name}_{_format_eval_component_summary(metrics)}"
                        for name, metrics in eval_results.items()
                    ]
                ),
                flush=True,
            )
            for name, metrics in eval_results.items():
                _print_eval_timeseries(name, metrics)

            if monitor < best_metric:
                best_metric = monitor
                best_payload = {
                    "iter": step,
                    "best_metric": best_metric,
                    "train_loss": float(loss.item()),
                    "train_rel": float(train_rel.item()),
                    "teacher_rel": float(teacher_rel.item()),
                    "teacher_rmse": float(rmse.item()),
                    "rollout_steps": rollout_steps,
                    "repeat_updates": repeat_updates,
                    "eval": eval_results,
                }
                _save_checkpoint(
                    artifacts["best_ckpt"],
                    student_model,
                    {
                        "config": vars(cfg),
                        "model_name": cfg.model_name,
                        "monitor": monitor_name,
                        **best_payload,
                    },
                )

        _append_history(artifacts["history_csv"], row)

    if getattr(cfg, "save_last_checkpoint", False):
        _save_checkpoint(
            artifacts["last_ckpt"],
            student_model,
            {
                "config": vars(cfg),
                "model_name": cfg.model_name,
                "iter": cfg.num_iterations,
                "best_metric": best_metric,
                "best_payload": best_payload,
            },
        )
    else:
        print("skip last checkpoint save: save_last_checkpoint=False", flush=True)

    summary = {
        "model_name": cfg.model_name,
        "teacher_model_name": getattr(cfg, "teacher_model_name", ""),
        "best_metric": best_metric,
        "best_checkpoint": str(artifacts["best_ckpt"].resolve()),
        "last_checkpoint": str(artifacts["last_ckpt"].resolve()) if getattr(cfg, "save_last_checkpoint", False) else "",
        "history_csv": str(artifacts["history_csv"].resolve()),
        "eval_splits": list(eval_cases.keys()),
        "teacher_steps_per_student": int(cfg.teacher_steps_per_student),
        "rollout_dt": float(cfg.rollout_dt),
        "teacher_rollout_dt": float(cfg.teacher_rollout_dt),
    }
    if best_payload:
        summary["best_payload"] = best_payload
    save_json(artifacts["summary_json"], summary)
