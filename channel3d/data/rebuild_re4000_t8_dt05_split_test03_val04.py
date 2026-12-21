from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent
OLD_DIR = ROOT / "dataset_128_re4000_t8_pg005_n10_dt05_v1"
OUT_DIR = ROOT / "dataset_128_re4000_t8_pg005_n10_dt05_split_test03_val04_v1"

OLD_TRAIN = OLD_DIR / "sample_train_channel3dv7_re4000_t8_dt05_n8_v1.pt"
OLD_TEST = OLD_DIR / "sample_test_channel3dv7_re4000_t8_dt05_n2_v1.pt"

TRAIN_INDICES = [0, 1, 2, 5, 6, 7, 8, 9]
VAL_INDICES = [4]
TEST_INDICES = [3]


def safe_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu")


def unwrap(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict) and isinstance(payload.get("sample"), dict):
        return payload["sample"]
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Unsupported payload type: {type(payload)!r}")


def relative_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-7) -> torch.Tensor:
    pred_flat = pred.reshape(pred.shape[0], -1).float()
    target_flat = target.reshape(target.shape[0], -1).float()
    return torch.norm(pred_flat - target_flat, dim=1) / torch.norm(target_flat, dim=1).clamp_min(eps)


def source_files(sample: dict[str, Any]) -> list[str]:
    data_cfg = sample.get("data_cfg", {})
    if isinstance(data_cfg, dict) and isinstance(data_cfg.get("source_files"), list):
        return [str(x) for x in data_cfg["source_files"]]
    return []


def build_full_sample() -> tuple[dict[str, Any], list[int], list[str]]:
    train_payload = safe_load(OLD_TRAIN)
    test_payload = safe_load(OLD_TEST)
    old_train = unwrap(train_payload)
    old_test = unwrap(test_payload)

    old_train_indices = list(range(0, int(old_train["trajectory_true"].shape[0])))
    old_test_indices = list(range(8, 8 + int(old_test["trajectory_true"].shape[0])))
    global_indices = old_train_indices + old_test_indices
    full_sources = source_files(old_train) + source_files(old_test)

    full: dict[str, Any] = {}
    for key, value in old_train.items():
        if torch.is_tensor(value) and key != "time_points":
            other = old_test.get(key)
            if torch.is_tensor(other) and other.ndim == value.ndim and other.shape[1:] == value.shape[1:]:
                full[key] = torch.cat([value.detach().cpu(), other.detach().cpu()], dim=0).contiguous()
            else:
                full[key] = value.detach().cpu()
        elif key == "time_points" and torch.is_tensor(value):
            full[key] = value.detach().cpu().clone()
        elif key == "data_cfg" and isinstance(value, dict):
            data_cfg = dict(value)
            data_cfg["N"] = len(global_indices)
            data_cfg["source_split"] = "reconstructed_from_old_train_test"
            data_cfg["source_old_train"] = str(OLD_TRAIN)
            data_cfg["source_old_test"] = str(OLD_TEST)
            data_cfg["original_trajectory_indices"] = global_indices
            data_cfg["source_files"] = full_sources
            full[key] = data_cfg
        else:
            full[key] = value

    full["u0"] = full["trajectory_true"][..., 0, :].contiguous()
    full["uT"] = full["trajectory_true"][..., -1, :].contiguous()
    full["identity_err"] = float(relative_l2(full["u0"], full["uT"]).mean().item())
    return full, global_indices, full_sources


def subset_sample(
    full: dict[str, Any],
    *,
    indices: list[int],
    name: str,
    split: str,
    full_sources: list[str],
) -> dict[str, Any]:
    index_tensor = torch.as_tensor(indices, dtype=torch.long)
    out: dict[str, Any] = {}
    total_n = int(full["trajectory_true"].shape[0])
    for key, value in full.items():
        if torch.is_tensor(value) and key != "time_points" and value.ndim > 0 and value.shape[0] == total_n:
            out[key] = value.index_select(0, index_tensor).contiguous()
        elif key == "time_points" and torch.is_tensor(value):
            out[key] = value.clone().contiguous()
        elif key == "data_cfg" and isinstance(value, dict):
            data_cfg = dict(value)
            data_cfg["N"] = len(indices)
            data_cfg["name"] = name
            data_cfg["split"] = split
            data_cfg["original_trajectory_indices"] = list(indices)
            data_cfg["source_files"] = [full_sources[i] for i in indices] if full_sources else []
            out[key] = data_cfg
        elif key != "identity_err":
            out[key] = value

    out["u0"] = out["trajectory_true"][..., 0, :].contiguous()
    out["uT"] = out["trajectory_true"][..., -1, :].contiguous()
    out["identity_err"] = float(relative_l2(out["u0"], out["uT"]).mean().item())
    return out


def write_split(name: str, split: str, indices: list[int], output_path: Path, full: dict[str, Any], sources: list[str]) -> None:
    sample = subset_sample(full, indices=indices, name=name, split=split, full_sources=sources)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample": sample,
        "config": {
            "name": name,
            "split": split,
            "source_old_train": str(OLD_TRAIN),
            "source_old_test": str(OLD_TEST),
            "original_trajectory_indices": indices,
            "source_files": [sources[i] for i in indices] if sources else [],
        },
    }
    torch.save(payload, output_path)
    summary = {
        "name": name,
        "split": split,
        "output_path": str(output_path.resolve()),
        "num_trajectories": int(sample["trajectory_true"].shape[0]),
        "trajectory_shape": list(sample["trajectory_true"].shape),
        "time_points": [float(x) for x in sample["time_points"].float().tolist()],
        "param": sample["param"].float().tolist() if torch.is_tensor(sample.get("param")) else None,
        "identity_err": sample["identity_err"],
        "original_trajectory_indices": indices,
        "source_files": [sources[i] for i in indices] if sources else [],
    }
    with output_path.with_suffix(".summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(
        f"[saved] {split} {output_path} shape={summary['trajectory_shape']} "
        f"identity={summary['identity_err']:.6e} indices={indices}",
        flush=True,
    )
    del payload, sample
    gc.collect()


def main() -> None:
    full, global_indices, sources = build_full_sample()
    if global_indices != list(range(10)):
        raise ValueError(f"Expected reconstructed global indices 0..9, got {global_indices}")
    if int(full["trajectory_true"].shape[0]) != 10:
        raise ValueError(f"Expected 10 trajectories, got {tuple(full['trajectory_true'].shape)}")

    write_split(
        "channel3dv7_re4000_t8_dt05_train8_test03_val04_v1",
        "train",
        TRAIN_INDICES,
        OUT_DIR / "sample_train_channel3dv7_re4000_t8_dt05_n8_test03_val04_v1.pt",
        full,
        sources,
    )
    write_split(
        "channel3dv7_re4000_t8_dt05_val_traj04_v1",
        "val",
        VAL_INDICES,
        OUT_DIR / "sample_val_channel3dv7_re4000_t8_dt05_traj04_n1_v1.pt",
        full,
        sources,
    )
    write_split(
        "channel3dv7_re4000_t8_dt05_test_traj03_v1",
        "test",
        TEST_INDICES,
        OUT_DIR / "sample_test_channel3dv7_re4000_t8_dt05_traj03_n1_v1.pt",
        full,
        sources,
    )

    split_summary = {
        "output_dir": str(OUT_DIR.resolve()),
        "source_old_train": str(OLD_TRAIN),
        "source_old_test": str(OLD_TEST),
        "train_indices": TRAIN_INDICES,
        "val_indices": VAL_INDICES,
        "test_indices": TEST_INDICES,
        "note": "Reconstructed from old dt=0.5 128^2x64 train/test payloads. Original 256 trajectory files were not present.",
    }
    (OUT_DIR / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    print(f"[saved] split summary {(OUT_DIR / 'split_summary.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
