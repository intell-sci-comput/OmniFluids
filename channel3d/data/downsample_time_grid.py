from __future__ import annotations

import argparse
from pathlib import Path

import torch


def safe_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu")


def relative_l2_mean(u0: torch.Tensor, uT: torch.Tensor, eps: float = 1.0e-8) -> float:
    u0f = u0.reshape(u0.shape[0], -1).float()
    uTf = uT.reshape(uT.shape[0], -1).float()
    rel = torch.norm(u0f - uTf, dim=1) / torch.norm(uTf, dim=1).clamp_min(eps)
    return float(rel.mean().item())


def build_keep_indices(time_points: torch.Tensor, target_dt: float, tol: float = 1.0e-6) -> torch.Tensor:
    start = float(time_points[0].item())
    keep = []
    for idx, t in enumerate(time_points.tolist()):
        steps = round((float(t) - start) / target_dt)
        if abs((start + steps * target_dt) - float(t)) <= tol:
            keep.append(idx)
    if not keep:
        raise ValueError("No matching time points found for requested target_dt.")
    if keep[0] != 0:
        raise ValueError("Expected to keep the initial state at t=0.")
    return torch.tensor(keep, dtype=torch.long)


def rewrite_payload(src_path: Path, dst_path: Path, target_dt: float) -> None:
    payload = safe_load(src_path)
    sample = payload["sample"] if isinstance(payload, dict) and "sample" in payload else payload

    time_points = sample["time_points"].detach().cpu().float()
    keep = build_keep_indices(time_points, target_dt=target_dt)

    new_sample = dict(sample)
    new_time_points = time_points[keep]
    new_traj = sample["trajectory_true"].index_select(-2, keep)
    new_uT = new_traj[..., -1, :]

    new_sample["time_points"] = new_time_points
    new_sample["trajectory_true"] = new_traj
    new_sample["uT"] = new_uT
    new_sample["identity_err"] = relative_l2_mean(sample["u0"], new_uT)

    data_cfg = dict(new_sample.get("data_cfg", {}))
    data_cfg["rollout_dt"] = float(target_dt)
    data_cfg["save_dt"] = float(target_dt)
    data_cfg["record_steps"] = int(new_time_points.numel() - 1)
    data_cfg["time_grid_source"] = str(src_path.resolve())
    data_cfg["time_grid_downsampled_from"] = float(time_points[1].item() - time_points[0].item())
    new_sample["data_cfg"] = data_cfg

    out_payload = dict(payload) if isinstance(payload, dict) else {"sample": new_sample}
    out_payload["sample"] = new_sample
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, dst_path)

    print(
        f"[ok] {src_path.name} -> {dst_path.name} "
        f"time_points={time_points.numel()}->{new_time_points.numel()} "
        f"dt={float(new_time_points[1].item() - new_time_points[0].item()) if new_time_points.numel() > 1 else 0.0:.6f} "
        f"identity_err={new_sample['identity_err']:.6e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Downsample saved trajectory payloads onto a coarser time grid.")
    parser.add_argument("--input_paths", nargs="+", required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--target_dt", type=float, required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    for raw_path in args.input_paths:
        src_path = Path(raw_path).expanduser().resolve()
        rewrite_payload(src_path, output_dir / src_path.name, target_dt=float(args.target_dt))


if __name__ == "__main__":
    main()
