import math
from pathlib import Path

import torch


DATA_ROOT = Path(__file__).resolve().parent / "data"
FAMILIES = {"kse2d": "KSE_2D", "nse2d": "NSE_2D", "nse3d": "NSE_3D"}


def load_split(root, benchmark, case, split, size, rollout_dt, count=None):
    family = FAMILIES[benchmark]
    folder = Path(root).expanduser() / family / case
    stem = f"{family}_{split}"
    is_3d = benchmark == "nse3d"
    suffix = "visc" if is_3d else "param"

    def read(name):
        return torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)

    field, param = read(stem), read(f"{stem}_{suffix}")
    dims = 3 if is_3d else 2
    n, grid = field.shape[:2]
    shapes = {"kse2d": (n, 2), "nse2d": (n, grid, grid, 2), "nse3d": (n,)}
    if field.ndim != (6 if is_3d else 4) or field.shape[1:dims+1] != (grid,) * dims:
        raise ValueError(f"Invalid field shape for {stem}: {field.shape}")
    if param.shape != shapes[benchmark] or (is_3d and field.shape[-1] != 3):
        raise ValueError(f"Incompatible parameters or components for {stem}")
    if size < 1 or grid % size or (count is not None and not 1 <= count <= n):
        raise ValueError(f"Check size and num_train for {stem} with shape {field.shape}")

    intervals = field.shape[dims+1] - 1
    horizon = 5 if benchmark == "kse2d" else 10
    stride = rollout_dt * intervals / horizon
    step = round(stride)
    if step < 1 or not math.isclose(step, stride) or intervals % step:
        raise ValueError(f"rollout_dt={rollout_dt} does not align with {stem}")

    spatial = (slice(count),) + (slice(None, None, grid // size),) * dims
    field = field[spatial + (slice(None, None, 1 if split == "train" else step),)]
    param = param[spatial] if benchmark == "nse2d" else param[:count]
    return field.float(), param.float(), step


def load_finetune(cfg, benchmark):
    def load(split, count=None):
        return load_split(cfg.data_path, benchmark, cfg.data_name, split, cfg.size, cfg.rollout_DT, count)

    train, param, step = load("train", cfg.num_train)
    if benchmark != "nse3d" and 2 * step >= train.shape[-1]:
        raise ValueError("Two rollout steps are required for 2D fine-tuning")
    return train, param.to(cfg.device), step, load("val")[:2], load("test")[:2]


@torch.no_grad()
def evaluate(cfg, net, field, param, **kwargs):
    device = getattr(cfg, "device_test", None) or cfg.device
    net.to(device).eval()
    param = param.to(device)
    is_3d = field.ndim == 6
    frames = field.movedim(-2 if is_3d else -1, 0)
    state = frames[0].to(device)
    errors = []
    for i, frame in enumerate(frames[1:], 1):
        state = net(state if is_3d else state[..., None], param, **kwargs)[..., -1]
        target = frame.to(device)
        error = (state - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)
        errors.append(error.mean().item())
        print(i, "relative L2 error", errors[-1])
    net.to(cfg.device)
    mean = sum(errors) / len(errors)
    print("Mean relative L2 error", mean)
    return mean

