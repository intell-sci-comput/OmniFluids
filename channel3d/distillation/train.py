from __future__ import annotations

import copy
import csv
import importlib.util
import math
from pathlib import Path
from typing import Any, Dict

import torch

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
        time_points = case["time_points"].to(device=device, dtype=torch.float32)
        num_traj = int(case["u0"].shape[0])
        eval_batch_size = max(1, int(getattr(cfg, "eval_batch_size", 1)))

        final_vals = []
        mean_vals = []
        first_vals = []
        term_vals = []
        per_time_vals = []

        for start in range(0, num_traj, eval_batch_size):
            end = min(start + eval_batch_size, num_traj)
            u0 = case["u0"][start:end].to(device=device, dtype=torch.float32)
            param = case["param"][start:end].to(device=device, dtype=torch.float32)
            target = case["trajectory_true"][start:end].to(device=device, dtype=torch.float32)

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
            for t_idx in range(target.shape[-2]):
                errs.append(relative_l2(pred[..., t_idx, :].float(), target[..., t_idx, :]))
            err_t = torch.stack(errs, dim=1)

            final_vals.append(err_t[:, -1].detach().cpu())
            mean_vals.append((err_t[:, 1:].mean(dim=1) if err_t.shape[1] > 1 else err_t[:, -1]).detach().cpu())
            first_vals.append((err_t[:, 1] if err_t.shape[1] > 1 else err_t[:, -1]).detach().cpu())
            per_time_vals.append(err_t.detach().cpu())

            if "uT" in case and torch.is_tensor(case["uT"]):
                uT = case["uT"][start:end].to(device=device, dtype=torch.float32)
                term_vals.append(relative_l2(pred[..., -1, :].float(), uT).detach().cpu())

        final_err = float(torch.cat(final_vals).mean().item())
        mean_rollout_err = float(torch.cat(mean_vals).mean().item())
        first_step_err = float(torch.cat(first_vals).mean().item())

        out = {
            "final_err": final_err,
            "mean_rollout_err": mean_rollout_err,
            "first_step_err": first_step_err,
            "num_traj": num_traj,
            "num_times": int(time_points.numel()),
            "time_points": [float(x) for x in time_points.detach().cpu().tolist()],
            "per_time_rel_err": [float(x) for x in torch.cat(per_time_vals, dim=0).mean(dim=0).tolist()],
        }

        if term_vals:
            out["terminal_err_from_uT"] = float(torch.cat(term_vals).mean().item())

    del eval_model
    return out


def _print_eval_timeseries(split: str, metrics: Dict[str, Any]) -> None:
    time_points = metrics.get("time_points", [])
    per_time = metrics.get("per_time_rel_err", [])
    if not time_points or not per_time:
        return
    print(f"{split} relative error by time step:", flush=True)
    for idx, (time_value, err_value) in enumerate(zip(time_points, per_time)):
        print(
            f"  {split} step={idx:03d} t={float(time_value):.6f} rel_err={float(err_value):.6e}",
            flush=True,
        )


def _write_history_header(path: Path) -> None:
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iter",
                "train_loss",
                "teacher_rel",
                "teacher_rmse",
                "repeat_updates",
                "lr",
                "val_final_err",
                "val_mean_rollout_err",
                "test_final_err",
                "test_mean_rollout_err",
            ]
        )


def _append_history(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                row.get("iter", ""),
                row.get("train_loss", ""),
                row.get("teacher_rel", ""),
                row.get("teacher_rmse", ""),
                row.get("repeat_updates", ""),
                row.get("lr", ""),
                row.get("val_final_err", ""),
                row.get("val_mean_rollout_err", ""),
                row.get("test_final_err", ""),
                row.get("test_mean_rollout_err", ""),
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
        train_source = StudentWindowPool([Path(p) for p in cfg.train_sample_paths], target_dt=cfg.rollout_dt)
    else:
        train_source = build_training_sampler(cfg, device)

    _write_history_header(artifacts["history_csv"])

    best_metric = float("inf")
    best_payload: Dict[str, Any] = {}

    for step in range(cfg.num_iterations + 1):
        student_model.train()
        if cfg.train_mode == "dataset":
            batch = train_source.sample_batch(cfg.batch_size, device)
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
        last_loss = None
        last_teacher_rel = None
        last_rmse = None
        for _ in range(repeat_updates):
            pred = student_model(u0, param, inference=True)
            diff = pred - target
            rmse = torch.sqrt(torch.mean(diff.square()) + 1.0e-12)
            teacher_rel = relative_l2(pred.float(), target.float()).mean()
            loss = rmse

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), cfg.grad_clip)
            optimizer.step()

            last_loss = loss
            last_teacher_rel = teacher_rel
            last_rmse = rmse

        scheduler.step()

        loss = last_loss
        teacher_rel = last_teacher_rel
        rmse = last_rmse

        lr_now = float(optimizer.param_groups[0]["lr"])
        if step % cfg.log_every == 0 or step == cfg.num_iterations:
            print(
                f"iter={step:05d} loss={float(loss.item()):.6e} "
                f"teacher_rel={float(teacher_rel.item()):.6e} "
                f"teacher_rmse={float(rmse.item()):.6e} "
                f"repeat_updates={repeat_updates} "
                f"lr={lr_now:.3e}",
                flush=True,
            )

        row = {
            "iter": step,
            "train_loss": float(loss.item()),
            "teacher_rel": float(teacher_rel.item()),
            "teacher_rmse": float(rmse.item()),
            "repeat_updates": repeat_updates,
            "lr": lr_now,
        }

        should_eval = ((step > 0) and (step % cfg.eval_every == 0)) or (step == cfg.num_iterations)
        if should_eval:
            eval_results: Dict[str, Dict[str, float]] = {}
            if "val" in eval_cases:
                eval_results["val"] = evaluate_case(cfg, student_model, eval_cases["val"], device=device_eval)
                row["val_final_err"] = eval_results["val"]["final_err"]
                row["val_mean_rollout_err"] = eval_results["val"]["mean_rollout_err"]
            if "test" in eval_cases:
                eval_results["test"] = evaluate_case(cfg, student_model, eval_cases["test"], device=device_eval)
                row["test_final_err"] = eval_results["test"]["final_err"]
                row["test_mean_rollout_err"] = eval_results["test"]["mean_rollout_err"]

            if "val" in eval_results:
                monitor = eval_results["val"]["final_err"]
            elif "test" in eval_results:
                monitor = eval_results["test"]["final_err"]
            else:
                monitor = float(loss.item())

            print(
                "eval "
                + " ".join(
                    [
                        f"{name}_final={metrics['final_err']:.6e} {name}_mean={metrics['mean_rollout_err']:.6e}"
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
                    "teacher_rel": float(teacher_rel.item()),
                    "teacher_rmse": float(rmse.item()),
                    "repeat_updates": repeat_updates,
                    "eval": eval_results,
                }
                _save_checkpoint(
                    artifacts["best_ckpt"],
                    student_model,
                    {
                        "config": vars(cfg),
                        "model_name": cfg.model_name,
                        "monitor": "val_final_err" if "val" in eval_results else "test_final_err",
                        **best_payload,
                    },
                )

        _append_history(artifacts["history_csv"], row)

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

    summary = {
        "model_name": cfg.model_name,
        "teacher_model_name": getattr(cfg, "teacher_model_name", ""),
        "best_metric": best_metric,
        "best_checkpoint": str(artifacts["best_ckpt"].resolve()),
        "last_checkpoint": str(artifacts["last_ckpt"].resolve()),
        "history_csv": str(artifacts["history_csv"].resolve()),
        "eval_splits": list(eval_cases.keys()),
        "teacher_steps_per_student": int(cfg.teacher_steps_per_student),
        "rollout_dt": float(cfg.rollout_dt),
        "teacher_rollout_dt": float(cfg.teacher_rollout_dt),
    }
    if best_payload:
        summary["best_payload"] = best_payload
    save_json(artifacts["summary_json"], summary)
