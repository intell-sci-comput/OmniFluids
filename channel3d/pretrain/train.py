from __future__ import annotations

import copy
import csv
import importlib.util
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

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
    from .model import ChannelFFNOTeacher
    from .psm_loss import ChannelKMMPhysicsLoss, to_kmm_trajectory
    from .tools import (
        SamplePool,
        build_training_sampler,
        relative_l2,
        sample_training_batch,
        save_json,
    )
except ImportError:
    _model_mod = _load_local_module("channel3dv7_pretrain_model", "model.py")
    _loss_mod = _load_local_module("channel3dv7_pretrain_loss", "psm_loss.py")
    _tools_mod = _load_local_module("channel3dv7_pretrain_tools", "tools.py")

    ChannelFFNOTeacher = _model_mod.ChannelFFNOTeacher
    ChannelKMMPhysicsLoss = _loss_mod.ChannelKMMPhysicsLoss
    to_kmm_trajectory = _loss_mod.to_kmm_trajectory
    SamplePool = _tools_mod.SamplePool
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
            f"Please align the dataset save interval and the model rollout interval."
        )
    return rounded


def evaluate_case(
    cfg,
    model: ChannelFFNOTeacher,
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


def _rms_scalar(x: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(x.float().square()) + 1.0e-12).item())


def _wall_abs_max(pred: torch.Tensor) -> float:
    wall = torch.cat([pred[:, 0:1, ...], pred[:, -1:, ...]], dim=1)
    return float(wall.abs().max().item())


def _write_history_header(path: Path) -> None:
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iter",
                "train_loss",
                "eta",
                "v",
                "zero",
                "recon",
                "div",
                "bc",
                "mean_mode",
                "delta_first",
                "delta_final",
                "temporal_jump",
                "wall_abs_max",
                "y1_delta",
                "y2_delta",
                "y3_delta",
                "center_delta",
                "wall_vel",
                "wall_dyv",
                "wall_eta",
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
                row.get("eta", ""),
                row.get("v", ""),
                row.get("zero", ""),
                row.get("recon", ""),
                row.get("div", ""),
                row.get("bc", ""),
                row.get("mean_mode", ""),
                row.get("delta_first", ""),
                row.get("delta_final", ""),
                row.get("temporal_jump", ""),
                row.get("wall_abs_max", ""),
                row.get("y1_delta", ""),
                row.get("y2_delta", ""),
                row.get("y3_delta", ""),
                row.get("center_delta", ""),
                row.get("wall_vel", ""),
                row.get("wall_dyv", ""),
                row.get("wall_eta", ""),
                row.get("lr", ""),
                row.get("val_final_err", ""),
                row.get("val_mean_rollout_err", ""),
                row.get("test_final_err", ""),
                row.get("test_mean_rollout_err", ""),
            ]
        )


def _save_checkpoint(path: Path, model: ChannelFFNOTeacher, payload: Dict[str, Any]) -> None:
    ckpt = dict(payload)
    ckpt["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt, path)


def train(cfg, model: ChannelFFNOTeacher, artifacts: Dict[str, Path], eval_cases: Dict[str, Dict[str, Any]]) -> None:
    device = torch.device(cfg.device)
    device_eval = torch.device(cfg.device_test)
    device_loss = device_eval if device_eval != device else device

    loss_fn = ChannelKMMPhysicsLoss(
        Ny=cfg.ny,
        Nx=cfg.nx,
        Nz=cfg.nz,
        Lx=cfg.Lx,
        Lz=cfg.Lz,
        dt=cfg.rollout_dt / cfg.output_steps,
        default_pressure_grad=cfg.pressure_grad,
        weights=cfg.loss_weights,
    ).to(device_loss)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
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
        train_source = SamplePool([Path(p) for p in cfg.train_sample_paths])
    else:
        train_source = build_training_sampler(cfg, device)

    _write_history_header(artifacts["history_csv"])

    best_metric = float("inf")
    best_payload: Dict[str, Any] = {}
    printed_param_stats = False

    for step in range(cfg.num_iterations + 1):
        model.train()
        if cfg.train_mode == "dataset":
            batch = train_source.sample_batch(cfg.batch_size, device)
        else:
            batch = sample_training_batch(cfg, train_source, device)

        u0 = batch["u0"]
        param = batch["param"]
        if not printed_param_stats:
            printed_param_stats = True
            for idx in range(min(3, int(param.shape[-1]))):
                column = param[:, idx].detach().float().cpu()
                print(
                    f"param[{idx}] min={float(column.min().item()):.6e} "
                    f"max={float(column.max().item()):.6e} "
                    f"mean={float(column.mean().item()):.6e}",
                    flush=True,
                )

        future = model(u0, param, inference=False)
        with torch.no_grad():
            delta_all = future - u0.unsqueeze(-1)
            delta_first = _rms_scalar(future[..., 0] - u0)
            delta_final = _rms_scalar(future[..., -1] - u0)
            if future.shape[-1] > 1:
                temporal_jump = _rms_scalar(future[..., 1:] - future[..., :-1])
            else:
                temporal_jump = 0.0
            wall_abs_max = _wall_abs_max(future)
            y1_index = min(1, delta_all.shape[1] - 1)
            y2_index = min(2, delta_all.shape[1] - 1)
            y3_index = min(3, delta_all.shape[1] - 1)
            center_index = delta_all.shape[1] // 2
            y1_delta = _rms_scalar(delta_all[:, y1_index])
            y2_delta = _rms_scalar(delta_all[:, y2_index])
            y3_delta = _rms_scalar(delta_all[:, y3_index])
            center_delta = _rms_scalar(delta_all[:, center_index])
        trajectory = torch.cat([u0.unsqueeze(-1), future], dim=-1)
        loss_terms = loss_fn(
            to_kmm_trajectory(trajectory).to(device_loss),
            param.to(device_loss),
        )
        total = loss_terms["loss"]

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        lr_now = float(optimizer.param_groups[0]["lr"])
        if step % cfg.log_every == 0 or step == cfg.num_iterations:
            print(
                f"iter={step:05d} loss={float(total.item()):.6e} "
                f"eta={float(loss_terms['eta'].item()):.3e} "
                f"v={float(loss_terms['v'].item()):.3e} "
                f"zero={float(loss_terms['zero'].item()):.3e} "
                f"recon={float(loss_terms['recon'].item()):.3e} "
                f"div={float(loss_terms['div'].item()):.3e} "
                f"bc={float(loss_terms['bc'].item()):.3e} "
                f"mean_mode={float(loss_terms['mean_mode'].item()):.3e} "
                f"delta_first={delta_first:.3e} "
                f"delta_final={delta_final:.3e} "
                f"temporal_jump={temporal_jump:.3e} "
                f"wall_abs_max={wall_abs_max:.3e} "
                f"y1_delta={y1_delta:.3e} "
                f"y2_delta={y2_delta:.3e} "
                f"y3_delta={y3_delta:.3e} "
                f"center_delta={center_delta:.3e} "
                f"wall_vel={float(loss_terms['wall_vel'].item()):.3e} "
                f"wall_dyv={float(loss_terms['wall_dyv'].item()):.3e} "
                f"wall_eta={float(loss_terms['wall_eta'].item()):.3e} "
                f"lr={lr_now:.3e}",
                flush=True,
            )

        row = {
            "iter": step,
            "train_loss": float(total.item()),
            "eta": float(loss_terms["eta"].item()),
            "v": float(loss_terms["v"].item()),
            "zero": float(loss_terms["zero"].item()),
            "recon": float(loss_terms["recon"].item()),
            "div": float(loss_terms["div"].item()),
            "bc": float(loss_terms["bc"].item()),
            "mean_mode": float(loss_terms["mean_mode"].item()),
            "delta_first": delta_first,
            "delta_final": delta_final,
            "temporal_jump": temporal_jump,
            "wall_abs_max": wall_abs_max,
            "y1_delta": y1_delta,
            "y2_delta": y2_delta,
            "y3_delta": y3_delta,
            "center_delta": center_delta,
            "wall_vel": float(loss_terms["wall_vel"].item()),
            "wall_dyv": float(loss_terms["wall_dyv"].item()),
            "wall_eta": float(loss_terms["wall_eta"].item()),
            "lr": lr_now,
        }

        should_eval = ((step > 0) and (step % cfg.eval_every == 0)) or (step == cfg.num_iterations)
        if should_eval:
            eval_results: Dict[str, Dict[str, float]] = {}
            for name, case in eval_cases.items():
                eval_results[name] = evaluate_case(cfg, model, case, device=device_eval)
                if name == "val":
                    row["val_final_err"] = eval_results[name]["final_err"]
                    row["val_mean_rollout_err"] = eval_results[name]["mean_rollout_err"]
                elif name == "test":
                    row["test_final_err"] = eval_results[name]["final_err"]
                    row["test_mean_rollout_err"] = eval_results[name]["mean_rollout_err"]

            if "val" in eval_results:
                monitor = eval_results["val"]["final_err"]
            elif "test" in eval_results:
                monitor = eval_results["test"]["final_err"]
            elif getattr(cfg, "monitor_eval_case", "") and cfg.monitor_eval_case in eval_results:
                monitor = eval_results[cfg.monitor_eval_case]["final_err"]
            elif eval_results:
                first_name = next(iter(eval_results.keys()))
                monitor = eval_results[first_name]["final_err"]
            else:
                monitor = float(total.item())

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
                    "train_loss": float(total.item()),
                    "loss_terms": {k: float(v.item()) for k, v in loss_terms.items()},
                    "eval": eval_results,
                }
                _save_checkpoint(
                    artifacts["best_ckpt"],
                    model,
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
        model,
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
        "best_metric": best_metric,
        "best_checkpoint": str(artifacts["best_ckpt"].resolve()),
        "last_checkpoint": str(artifacts["last_ckpt"].resolve()),
        "history_csv": str(artifacts["history_csv"].resolve()),
        "eval_splits": list(eval_cases.keys()),
    }
    if best_payload:
        summary["best_payload"] = best_payload
    save_json(artifacts["summary_json"], summary)
