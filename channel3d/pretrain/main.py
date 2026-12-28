from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


def _load_local_module(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, THIS_DIR / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load local module {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

try:
    from .model import ChannelFFNOTeacher
    from .tools import (
        build_paths,
        count_parameters,
        infer_case_meta,
        load_sample_file,
        make_model_name,
        save_json,
        setup_seed,
    )
    from .train import train
except ImportError:
    _model_mod = _load_local_module("channel3dv7_pretrain_model", "model.py")
    _tools_mod = _load_local_module("channel3dv7_pretrain_tools", "tools.py")
    _train_mod = _load_local_module("channel3dv7_pretrain_train", "train.py")

    ChannelFFNOTeacher = _model_mod.ChannelFFNOTeacher
    build_paths = _tools_mod.build_paths
    count_parameters = _tools_mod.count_parameters
    infer_case_meta = _tools_mod.infer_case_meta
    load_sample_file = _tools_mod.load_sample_file
    make_model_name = _tools_mod.make_model_name
    save_json = _tools_mod.save_json
    setup_seed = _tools_mod.setup_seed
    train = _train_mod.train


def parse_range(text: str) -> list[float]:
    value = json.loads(text)
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"Expected a JSON list of length 2, got {text}")
    return [float(value[0]), float(value[1])]


def parse_sample_paths(values):
    return [str(Path(v).expanduser().resolve()) for v in values] if values else []


def parse_named_eval_cases_json(text: str) -> dict[str, str]:
    if not text:
        return {}
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("extra_eval_cases_json must decode to a JSON object of {name: path}.")
    out: dict[str, str] = {}
    for key, raw_path in value.items():
        out[str(key)] = str(Path(str(raw_path)).expanduser().resolve())
    return out


def parse_bool(text: str) -> bool:
    value = str(text).strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected a boolean value, got {text!r}")


def main(cfg) -> None:
    setup_seed(cfg.seed)

    root = Path(cfg.data_root).expanduser() / "Channel_3D" / "Re4000"
    dataset_dir = Path(cfg.dataset_dir or root).expanduser().resolve()
    cfg.dataset_dir = str(dataset_dir)
    cfg.val_sample_path = cfg.val_sample_path or str(dataset_dir / "Channel_3D_val.pt")
    cfg.extra_eval_cases = parse_named_eval_cases_json(cfg.extra_eval_cases_json)
    if cfg.train_mode == "dataset":
        cfg.train_sample_paths = parse_sample_paths(cfg.train_sample_paths)
        if not cfg.train_sample_paths:
            cfg.train_sample_paths = [str(dataset_dir / "Channel_3D_train.pt")]

    reference_case = load_sample_file(Path(cfg.val_sample_path), map_location="cpu")
    meta = infer_case_meta(reference_case)
    cfg.ny = meta["ny"]
    cfg.nx = meta["nx"]
    cfg.nz = meta["nz"]
    cfg.param_dim = meta["param_dim"]
    cfg.Lx = meta["Lx"]
    cfg.Lz = meta["Lz"]
    if cfg.rollout_dt is None:
        cfg.rollout_dt = meta["rollout_dt"]

    if cfg.rollout_dt is None:
        cfg.rollout_dt = 0.1

    cfg.file_name = cfg.file_name or "channel3dv7_pure_physics"
    cfg.model_name = make_model_name(cfg)
    cfg.loss_weights = {
        "eta": cfg.w_eta,
        "v": cfg.w_v,
        "zero": cfg.w_zero,
        "recon": cfg.w_recon,
        "div": cfg.w_div,
        "bc": cfg.w_bc,
        "mean_mode": cfg.w_mean_mode,
    }

    base_dir = Path(__file__).resolve().parent
    artifacts = build_paths(base_dir, cfg.file_name, cfg.model_name)
    save_json(artifacts["config_json"], vars(cfg))

    print("--------args----------")
    for key in sorted(vars(cfg)):
        print(f"{key}: {getattr(cfg, key)}")
    print("--------args----------")

    model = ChannelFFNOTeacher(
        ny=cfg.ny,
        nx=cfg.nx,
        nz=cfg.nz,
        param_dim=cfg.param_dim,
        modes_x=cfg.modes_x,
        modes_y=cfg.modes_y,
        modes_z=cfg.modes_z,
        width=cfg.width,
        output_steps=cfg.output_steps,
        n_layers=cfg.n_layers,
        factor=cfg.factor,
        n_ff_layers=cfg.n_ff_layers,
        update_scale=cfg.update_scale,
        Lx=cfg.Lx,
        Lz=cfg.Lz,
        time_parameterization=cfg.time_parameterization,
        lift_target_y1=cfg.lift_target_y1,
        lift_target_y1_tangent=cfg.lift_target_y1_tangent,
        lift_target_y1_normal=cfg.lift_target_y1_normal,
        lift_blend_lambda=cfg.lift_blend_lambda,
        use_v_bc_projector=cfg.use_v_bc_projector,
        use_stem_conv=cfg.use_stem_conv,
        use_block_conv=cfg.use_block_conv,
        use_tail_conv=cfg.use_tail_conv,
        use_delta_refiner=cfg.use_delta_refiner,
        projected_residual_scale=cfg.projected_residual_scale,
        legacy_branch_scale=cfg.legacy_branch_scale,
        free_branch_scale=cfg.free_branch_scale,
    )
    print(f"params: {count_parameters(model) / 1_000_000.0:.3f} M")

    eval_cases = {}
    if cfg.val_sample_path:
        eval_cases["val"] = reference_case
    if cfg.test_sample_path:
        eval_cases["test"] = load_sample_file(Path(cfg.test_sample_path), map_location="cpu")
    for name, sample_path in cfg.extra_eval_cases.items():
        if name in eval_cases:
            raise ValueError(f"Duplicate eval case name: {name}")
        eval_cases[name] = load_sample_file(Path(sample_path), map_location="cpu")

    train(cfg, model, artifacts, eval_cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Physics pretraining for channel3dv7 teacher.")

    parser.add_argument("--data_root", default=str(THIS_DIR.parents[1] / "data"))
    parser.add_argument("--dataset_dir", default="")
    parser.add_argument("--train_mode", type=str, default='sampler', choices=["sampler", "dataset"])
    parser.add_argument("--train_sample_paths", nargs="*", default=[], help="optional training Channel_3D_<split>.pt files")
    parser.add_argument("--val_sample_path", type=str, default="", help="optional validation Channel_3D_<split>.pt")
    parser.add_argument("--test_sample_path", type=str, default="", help="optional test Channel_3D_<split>.pt")
    parser.add_argument(
        "--extra_eval_cases_json",
        type=str,
        default="",
        help='optional JSON object of named eval cases, e.g. {"re2000": "/path/to/sample.pt"}',
    )
    parser.add_argument("--file_name", type=str, default='channel3d_pretrain', help="log grouping name")
    parser.add_argument("--device", type=str, default='cuda:0', help="training device")
    parser.add_argument("--device_test", type=str, default='cuda:0', help="evaluation device")
    parser.add_argument("--seed", type=int, default=0, help="random seed")

    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--nz", type=int, default=64)
    parser.add_argument("--param_dim", type=int, default=3)
    parser.add_argument("--Lx", type=float, default=6.283185307179586)
    parser.add_argument("--Lz", type=float, default=3.141592653589793)

    parser.add_argument("--modes_x", type=int, default=64)
    parser.add_argument("--modes_y", type=int, default=64)
    parser.add_argument("--modes_z", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--n_ff_layers", type=int, default=2)
    parser.add_argument("--update_scale", type=float, default=0.25)
    parser.add_argument("--output_steps", type=int, default=40)
    parser.add_argument(
        "--time_parameterization",
        type=str,
        default='rational_lift_tanh',
        choices=[
            "old_ramp_tanh",
            "legacy_lift_tanh",
            "linear_lift_tanh",
            "absquadratic_lift_tanh",
            "rational_lift_tanh",
            "exponential_lift_tanh",
            "component_rational_lift_tanh",
            "component_exponential_lift_tanh",
            "component_lift_blend_tanh",
            "projected_ramp_tanh",
            "projected_cumsum_tanh",
            "legacy_plus_projected_tanh",
        ],
    )
    parser.add_argument("--lift_target_y1", type=float, default=0.0001)
    parser.add_argument("--lift_target_y1_tangent", type=float, default=0.001)
    parser.add_argument("--lift_target_y1_normal", type=float, default=0.0001)
    parser.add_argument("--lift_blend_lambda", type=float, default=0.1)
    parser.add_argument("--use_v_bc_projector", type=parse_bool, default=False)
    parser.add_argument("--use_stem_conv", type=parse_bool, default=False)
    parser.add_argument("--use_block_conv", type=parse_bool, default=False)
    parser.add_argument("--use_tail_conv", type=parse_bool, default=False)
    parser.add_argument("--use_delta_refiner", type=parse_bool, default=False)
    parser.add_argument("--projected_residual_scale", type=float, default=1.0)
    parser.add_argument("--legacy_branch_scale", type=float, default=1.0)
    parser.add_argument("--free_branch_scale", type=float, default=1.0)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_iterations", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--pct_start", type=float, default=0.1)
    parser.add_argument("--div_factor", type=float, default=25.0)
    parser.add_argument("--final_div_factor", type=float, default=10000.0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--eval_batch_size", type=int, default=2)

    parser.add_argument("--rollout_dt", type=float, default=0.1, help="physical time covered by one model rollout")

    parser.add_argument("--re_range", type=str, default='[2000.0, 4000.0]', help="JSON list [Re_min, Re_max]")
    parser.add_argument("--ubulk_min", type=float, default=0.28)
    parser.add_argument("--ubulk_max", type=float, default=0.36)
    parser.add_argument("--pressure_grad", type=float, default=0.05)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--num_terms", type=int, default=12)
    parser.add_argument("--max_mode_x", type=int, default=4)
    parser.add_argument("--max_mode_y", type=int, default=4)
    parser.add_argument("--max_mode_z", type=int, default=4)
    parser.add_argument("--profile_kind", type=str, default='parabolic', choices=["parabolic", "powerlaw"])

    parser.add_argument("--w_eta", type=float, default=1000.0)
    parser.add_argument("--w_v", type=float, default=10000.0)
    parser.add_argument("--w_zero", type=float, default=1000.0)
    parser.add_argument("--w_recon", type=float, default=0.0)
    parser.add_argument("--w_div", type=float, default=10000.0)
    parser.add_argument("--w_bc", type=float, default=0.0)
    parser.add_argument("--w_mean_mode", type=float, default=0.0)

    cfg = parser.parse_args()
    cfg.re_range = parse_range(cfg.re_range)
    main(cfg)
