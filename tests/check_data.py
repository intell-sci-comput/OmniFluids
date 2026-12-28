import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fluid_data import DATA_ROOT, load_split
from channel3d.pretrain.tools import load_sample_file


def check(root):
    cases = {
        "kse2d": ("Alpha0.2_Beta0.5", "Alpha1_Beta1"),
        "nse2d": ("Re2000", "Re4000"),
        "nse3d": ("Re2000", "Re3000"),
    }
    for bench, names in cases.items():
        axis = -2 if bench == "nse3d" else -1
        horizon = 5 if bench == "kse2d" else 10
        size = 32 if bench == "kse2d" else 128
        for name in ("Multi", *names):
            splits = ("test",) if name == "Multi" else ("train", "val", "test")
            for split in splits:
                x, p, step = load_split(root, bench, name, split, size, 1.0)
                assert x.shape[axis] == 1 + horizon * (step if split == "train" else 1)
                assert torch.isfinite(x[(slice(None),) + (0,) * (axis + x.ndim - 1)]).all()
                assert torch.isfinite(p).all()
                print(bench, name, split, tuple(x.shape), tuple(p.shape), step)
    for split, n in (("train", 8), ("val", 1), ("test", 1)):
        case = load_sample_file(root / "Channel_3D" / "Re4000" / f"Channel_3D_{split}.pt")
        x = case["trajectory_true"]
        assert x.shape == (n, 128, 128, 64, 17, 3)
        assert case["param"].shape == (n, 3)
        assert torch.equal(case["time_points"], torch.arange(17) * 0.5)
        assert torch.equal(x[:, 0, 0, 0, 0], case["u0"][:, 0, 0, 0])
        print("Channel_3D", split, tuple(x.shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    check(parser.parse_args().data_root.expanduser())

