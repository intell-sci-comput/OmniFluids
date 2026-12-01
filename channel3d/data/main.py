import argparse
import json
import os

from generate_data import DEFAULT_OUTPUT_ROOT, generate_supervised_sample, save_supervised_sample

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def parse_range(text):
    value = json.loads(text)
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"expected a JSON list of length 2, got {text}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate notebook-compatible channel-flow samples for channel3dv7."
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="used device")
    parser.add_argument("--seed", type=int, default=0, help="seed")
    parser.add_argument("--N", type=int, default=1, help="number of trajectories in the sample batch")
    parser.add_argument("--batch_size", type=int, default=1, help="solver batch size used internally during generation")
    parser.add_argument("--ny", type=int, default=256, help="wall-normal grid size")
    parser.add_argument("--nx", type=int, default=256, help="streamwise grid size")
    parser.add_argument("--nz", type=int, default=128, help="spanwise grid size")
    parser.add_argument("--re", type=str, default="[200.0, 200.0]", help="Re range as JSON list")
    parser.add_argument("--ubulk", type=str, default="[0.1, 0.2]", help="bulk range as JSON list")
    parser.add_argument("--pressure_grad", type=float, default=0.05, help="constant driving term")
    parser.add_argument("--name", type=str, default="channel3dv7_supervised_case_v1", help="sample name")
    parser.add_argument("--T", type=float, default=2.0, help="final time")
    parser.add_argument("--dt", type=float, default=5.0e-4, help="time step")
    parser.add_argument("--record_steps", type=int, default=20, help="number of stored future frames")
    parser.add_argument("--Lx", type=float, default=2 * 3.141592653589793, help="streamwise period length")
    parser.add_argument("--Lz", type=float, default=3.141592653589793, help="spanwise period length")
    parser.add_argument("--noise", type=float, default=0.08, help="fluctuation amplitude")
    parser.add_argument("--profile_kind", type=str, default="parabolic", choices=["parabolic", "powerlaw"])
    parser.add_argument("--num_terms", type=int, default=12, help="number of random basis terms")
    parser.add_argument("--max_mode_x", type=int, default=4, help="max x mode")
    parser.add_argument("--max_mode_y", type=int, default=4, help="max y mode")
    parser.add_argument("--max_mode_z", type=int, default=4, help="max z mode")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT / "dataset"),
        help="where to save sample_<name>.pt",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT / "log"),
        help="where to save cfg and summary",
    )

    cfg = parser.parse_args()
    cfg.re = parse_range(cfg.re)
    cfg.ubulk = parse_range(cfg.ubulk)

    sample = generate_supervised_sample(cfg)
    sample_path = save_supervised_sample(sample, cfg)
    print(f"saved to {sample_path.resolve()}")
