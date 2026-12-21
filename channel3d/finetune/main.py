from __future__ import annotations

import argparse
import importlib.util
import inspect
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
    from .model import ChannelFFNOTeacher, ChannelFFNOStudent
    from .tools import (
        DEFAULT_DATASET_DIR,
        build_paths,
        coarsen_case_timepoints,
        count_parameters,
        discover_latest_sample,
        infer_case_meta,
        load_sample_file,
        make_model_name,
        safe_torch_load,
        save_json,
        setup_seed,
    )
    from .train import train
except ImportError:
    _model_mod = _load_local_module("channel3dv7_pretrain_student_model", "model.py")
    _tools_mod = _load_local_module("channel3dv7_pretrain_student_tools", "tools.py")
    _train_mod = _load_local_module("channel3dv7_pretrain_student_train", "train.py")

    ChannelFFNOTeacher = _model_mod.ChannelFFNOTeacher
    ChannelFFNOStudent = _model_mod.ChannelFFNOStudent
    DEFAULT_DATASET_DIR = _tools_mod.DEFAULT_DATASET_DIR
    build_paths = _tools_mod.build_paths
    coarsen_case_timepoints = _tools_mod.coarsen_case_timepoints
    count_parameters = _tools_mod.count_parameters
    discover_latest_sample = _tools_mod.discover_latest_sample
    infer_case_meta = _tools_mod.infer_case_meta
    load_sample_file = _tools_mod.load_sample_file
    make_model_name = _tools_mod.make_model_name
    safe_torch_load = _tools_mod.safe_torch_load
    save_json = _tools_mod.save_json
    setup_seed = _tools_mod.setup_seed
    train = _train_mod.train


DEFAULT_TEACHER_CKPT = (THIS_DIR.parent / "pretrain" / "model" / "teacher.pt").resolve()


def parse_range(text: str) -> list[float]:
    value = json.loads(text)
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"Expected a JSON list of length 2, got {text}")
    return [float(value[0]), float(value[1])]


def parse_sample_paths(values):
    return [str(Path(v).expanduser().resolve()) for v in values] if values else []


def parse_component_weights(text: str | list[float] | tuple[float, float, float]) -> list[float]:
    if isinstance(text, (list, tuple)):
        values = [float(x) for x in text]
    else:
        cleaned = str(text).strip().replace("[", "").replace("]", "")
        values = [float(x.strip()) for x in cleaned.split(",") if x.strip()]
    if len(values) != 3:
        raise argparse.ArgumentTypeError(
            f"Expected three comma-separated component weights for u,v,w, got {text!r}"
        )
    if any(v < 0.0 for v in values) or sum(values) <= 0.0:
        raise argparse.ArgumentTypeError(f"Component weights must be non-negative with positive sum, got {values}")
    return values


def str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def resolve_eval_path(explicit_path: str, dataset_dir: Path, split: str) -> str:
    if explicit_path:
        return str(Path(explicit_path).expanduser().resolve())
    found = discover_latest_sample(dataset_dir, split)
    return str(found.resolve()) if found is not None else ""


def resolve_teacher_ckpt(explicit_path: str) -> Path:
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()
    return DEFAULT_TEACHER_CKPT


def build_model_kwargs(source_cfg: dict, fallback_cfg) -> dict:
    return {
        "ny": int(source_cfg.get("ny", fallback_cfg.ny)),
        "nx": int(source_cfg.get("nx", fallback_cfg.nx)),
        "nz": int(source_cfg.get("nz", fallback_cfg.nz)),
        "param_dim": int(source_cfg.get("param_dim", fallback_cfg.param_dim)),
        "modes_x": int(source_cfg.get("modes_x", fallback_cfg.modes_x)),
        "modes_y": int(source_cfg.get("modes_y", fallback_cfg.modes_y)),
        "modes_z": int(source_cfg.get("modes_z", fallback_cfg.modes_z)),
        "width": int(source_cfg.get("width", fallback_cfg.width)),
        "output_steps": int(source_cfg.get("output_steps", fallback_cfg.output_steps)),
        "n_layers": int(source_cfg.get("n_layers", fallback_cfg.n_layers)),
        "factor": int(source_cfg.get("factor", fallback_cfg.factor)),
        "n_ff_layers": int(source_cfg.get("n_ff_layers", fallback_cfg.n_ff_layers)),
        "update_scale": float(source_cfg.get("update_scale", fallback_cfg.update_scale)),
        "Lx": float(source_cfg.get("Lx", fallback_cfg.Lx)),
        "Lz": float(source_cfg.get("Lz", fallback_cfg.Lz)),
        "time_parameterization": str(source_cfg.get("time_parameterization", fallback_cfg.time_parameterization)),
        "lift_target_y1": float(source_cfg.get("lift_target_y1", fallback_cfg.lift_target_y1)),
        "lift_target_y1_tangent": float(
            source_cfg.get("lift_target_y1_tangent", fallback_cfg.lift_target_y1_tangent)
        ),
        "lift_target_y1_normal": float(
            source_cfg.get("lift_target_y1_normal", fallback_cfg.lift_target_y1_normal)
        ),
        "lift_blend_lambda": float(source_cfg.get("lift_blend_lambda", fallback_cfg.lift_blend_lambda)),
        "projected_residual_scale": float(
            source_cfg.get("projected_residual_scale", fallback_cfg.projected_residual_scale)
        ),
        "legacy_branch_scale": float(source_cfg.get("legacy_branch_scale", fallback_cfg.legacy_branch_scale)),
        "free_branch_scale": float(source_cfg.get("free_branch_scale", fallback_cfg.free_branch_scale)),
        "use_v_bc_projector": bool(source_cfg.get("use_v_bc_projector", fallback_cfg.use_v_bc_projector)),
        "use_stem_conv": bool(source_cfg.get("use_stem_conv", fallback_cfg.use_stem_conv)),
        "use_block_conv": bool(source_cfg.get("use_block_conv", fallback_cfg.use_block_conv)),
        "use_tail_conv": bool(source_cfg.get("use_tail_conv", fallback_cfg.use_tail_conv)),
        "use_delta_refiner": bool(source_cfg.get("use_delta_refiner", fallback_cfg.use_delta_refiner)),
        "enforce_wall": bool(source_cfg.get("enforce_wall", getattr(fallback_cfg, "enforce_wall", True))),
        "use_unet_branch": bool(source_cfg.get("use_unet_branch", getattr(fallback_cfg, "use_unet_branch", True))),
        "unet_base_channels": int(
            source_cfg.get("unet_base_channels", getattr(fallback_cfg, "unet_base_channels", 20))
        ),
        "unet_kernel_size": source_cfg.get("unet_kernel_size", getattr(fallback_cfg, "unet_kernel_size", 3)),
        "unet_y_padding_mode": str(
            source_cfg.get("unet_y_padding_mode", getattr(fallback_cfg, "unet_y_padding_mode", "replicate"))
        ),
        "unet_scale": float(source_cfg.get("unet_scale", getattr(fallback_cfg, "unet_scale", 1.0))),
        "unet_zero_init": bool(source_cfg.get("unet_zero_init", getattr(fallback_cfg, "unet_zero_init", True))),
        "unet_bc_mode": str(
            source_cfg.get("unet_bc_mode", getattr(fallback_cfg, "unet_bc_mode", "component_rational_lift"))
        ),
        "unet_lift_target_y1": float(
            source_cfg.get("unet_lift_target_y1", getattr(fallback_cfg, "unet_lift_target_y1", 1.0e-4))
        ),
        "unet_lift_target_y1_tangent": float(
            source_cfg.get(
                "unet_lift_target_y1_tangent",
                getattr(fallback_cfg, "unet_lift_target_y1_tangent", 1.0e-3),
            )
        ),
        "unet_lift_target_y1_normal": float(
            source_cfg.get(
                "unet_lift_target_y1_normal",
                getattr(fallback_cfg, "unet_lift_target_y1_normal", 5.0e-5),
            )
        ),
    }


def filter_ctor_kwargs(cls, kwargs: dict) -> dict:
    allowed = set(inspect.signature(cls.__init__).parameters.keys())
    allowed.discard("self")
    return {key: value for key, value in kwargs.items() if key in allowed}


def load_teacher_from_checkpoint(ckpt_path: Path, fallback_cfg):
    payload = safe_torch_load(ckpt_path, map_location="cpu")
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Teacher checkpoint {ckpt_path} does not contain a state_dict payload.")
    teacher_cfg = dict(payload.get("config", {}))
    teacher = ChannelFFNOTeacher(**filter_ctor_kwargs(ChannelFFNOTeacher, build_model_kwargs(teacher_cfg, fallback_cfg)))
    teacher.load_state_dict(payload["state_dict"], strict=True)
    return teacher, teacher_cfg


def load_student_initialization(student, ckpt_path: Path) -> None:
    payload = safe_torch_load(ckpt_path, map_location="cpu")
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Student init checkpoint {ckpt_path} does not contain a state_dict payload.")
    student.load_state_dict(payload["state_dict"], strict=True)


def main(cfg) -> None:
    setup_seed(cfg.seed)

    dataset_dir = Path(cfg.dataset_dir).expanduser().resolve()
    cfg.val_sample_path = resolve_eval_path(cfg.val_sample_path, dataset_dir, "val")
    cfg.test_sample_path = resolve_eval_path(cfg.test_sample_path, dataset_dir, "test")
    cfg.teacher_ckpt = str(resolve_teacher_ckpt(cfg.teacher_ckpt))
    if cfg.init_student_ckpt:
        cfg.init_student_ckpt = str(Path(cfg.init_student_ckpt).expanduser().resolve())

    if cfg.train_mode == "dataset":
        cfg.train_sample_paths = parse_sample_paths(cfg.train_sample_paths)
        if not cfg.train_sample_paths:
            train_auto = discover_latest_sample(dataset_dir, "train")
            if train_auto is not None:
                cfg.train_sample_paths = [str(train_auto.resolve())]

    reference_path = ""
    for candidate in [cfg.val_sample_path, cfg.test_sample_path] + list(getattr(cfg, "train_sample_paths", [])):
        if candidate:
            reference_path = candidate
            break

    if reference_path:
        reference_case = load_sample_file(Path(reference_path), map_location="cpu")
        meta = infer_case_meta(reference_case)
        cfg.ny = meta["ny"]
        cfg.nx = meta["nx"]
        cfg.nz = meta["nz"]
        cfg.param_dim = meta["param_dim"]
        cfg.Lx = meta["Lx"]
        cfg.Lz = meta["Lz"]
        cfg.eval_source_dt = meta["rollout_dt"]
    else:
        cfg.eval_source_dt = None

    if cfg.rollout_dt <= 0:
        raise ValueError("rollout_dt must be positive for student training.")
    if cfg.teacher_rollout_dt <= 0:
        raise ValueError("teacher_rollout_dt must be positive.")

    teacher_steps = round(cfg.rollout_dt / cfg.teacher_rollout_dt)
    if teacher_steps <= 0 or abs(teacher_steps * cfg.teacher_rollout_dt - cfg.rollout_dt) > 1.0e-6:
        raise ValueError(
            f"rollout_dt={cfg.rollout_dt} must be an integer multiple of teacher_rollout_dt={cfg.teacher_rollout_dt}."
        )
    cfg.teacher_steps_per_student = int(teacher_steps)

    teacher, teacher_cfg = load_teacher_from_checkpoint(Path(cfg.teacher_ckpt), cfg)
    cfg.teacher_model_name = str(teacher_cfg.get("model_name", Path(cfg.teacher_ckpt).stem))
    cfg.teacher_output_steps = int(teacher_cfg.get("output_steps", 20))

    cfg.file_name = cfg.file_name or "channel3dv7_student_dt02"
    cfg.model_name = make_model_name(cfg)

    base_dir = Path(__file__).resolve().parent
    artifacts = build_paths(base_dir, cfg.file_name, cfg.model_name)
    save_json(artifacts["config_json"], vars(cfg))

    print("--------args----------")
    for key in sorted(vars(cfg)):
        print(f"{key}: {getattr(cfg, key)}")
    print("--------args----------")

    student_kwargs = dict(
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
        projected_residual_scale=cfg.projected_residual_scale,
        legacy_branch_scale=cfg.legacy_branch_scale,
        free_branch_scale=cfg.free_branch_scale,
        use_v_bc_projector=cfg.use_v_bc_projector,
        use_stem_conv=cfg.use_stem_conv,
        use_block_conv=cfg.use_block_conv,
        use_tail_conv=cfg.use_tail_conv,
        use_delta_refiner=cfg.use_delta_refiner,
        enforce_wall=cfg.enforce_wall,
        use_unet_branch=cfg.use_unet_branch,
        unet_base_channels=cfg.unet_base_channels,
        unet_kernel_size=cfg.unet_kernel_size,
        unet_y_padding_mode=cfg.unet_y_padding_mode,
        unet_scale=cfg.unet_scale,
        unet_zero_init=cfg.unet_zero_init,
        unet_bc_mode=cfg.unet_bc_mode,
        unet_lift_target_y1=cfg.unet_lift_target_y1,
        unet_lift_target_y1_tangent=cfg.unet_lift_target_y1_tangent,
        unet_lift_target_y1_normal=cfg.unet_lift_target_y1_normal,
    )
    student = ChannelFFNOStudent(**filter_ctor_kwargs(ChannelFFNOStudent, student_kwargs))
    if cfg.init_student_ckpt:
        load_student_initialization(student, Path(cfg.init_student_ckpt))
        print(f"loaded student init: {cfg.init_student_ckpt}", flush=True)
    print(f"student params: {count_parameters(student) / 1_000_000.0:.3f} M")
    print(f"teacher params: {count_parameters(teacher) / 1_000_000.0:.3f} M")

    eval_cases = {}
    if cfg.val_sample_path:
        eval_cases["val"] = coarsen_case_timepoints(
            load_sample_file(Path(cfg.val_sample_path), map_location="cpu"),
            target_dt=cfg.rollout_dt,
        )
    if cfg.test_sample_path:
        eval_cases["test"] = coarsen_case_timepoints(
            load_sample_file(Path(cfg.test_sample_path), map_location="cpu"),
            target_dt=cfg.rollout_dt,
        )

    train(cfg, teacher, student, artifacts, eval_cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V6 delta-normalized component finetuning for channel3dv7 fnounet.")

    parser.add_argument("--dataset_dir", type=str, default=str(DEFAULT_DATASET_DIR), help="channel3dv7 dataset directory")
    parser.add_argument("--train_mode", type=str, default="sampler", choices=["sampler", "dataset"])
    parser.add_argument("--train_sample_paths", nargs="*", default=[], help="optional training sample_<name>.pt files")
    parser.add_argument("--val_sample_path", type=str, default="", help="optional validation sample_<name>.pt")
    parser.add_argument("--test_sample_path", type=str, default="", help="optional test sample_<name>.pt")
    parser.add_argument("--teacher_ckpt", type=str, default=str(DEFAULT_TEACHER_CKPT), help="Pass the final teacher checkpoint (*-last.pt) from pretraining")
    parser.add_argument("--init_student_ckpt", type=str, default="", help="optional student checkpoint to finetune from")

    parser.add_argument("--file_name", type=str, default="channel3dv7_finetune_fnounetv6_delta_balanced", help="log grouping name")
    parser.add_argument("--device", type=str, default="cuda:0", help="training device")
    parser.add_argument("--device_test", type=str, default="cuda:1", help="evaluation device")
    parser.add_argument("--seed", type=int, default=0, help="random seed")

    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--nz", type=int, default=64)
    parser.add_argument("--param_dim", type=int, default=3)
    parser.add_argument("--Lx", type=float, default=2.0 * 3.141592653589793)
    parser.add_argument("--Lz", type=float, default=1.0 * 3.141592653589793)

    parser.add_argument("--modes_x", type=int, default=64)
    parser.add_argument("--modes_y", type=int, default=64)
    parser.add_argument("--modes_z", type=int, default=64)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--n_ff_layers", type=int, default=2)
    parser.add_argument("--update_scale", type=float, default=0.25)
    parser.add_argument("--output_steps", type=int, default=1, help="student internal temporal slices within 1.0s rollout")
    parser.add_argument("--time_parameterization", type=str, default="component_rational_lift_tanh")
    parser.add_argument("--lift_target_y1", type=float, default=1e-4)
    parser.add_argument("--lift_target_y1_tangent", type=float, default=1e-3)
    parser.add_argument("--lift_target_y1_normal", type=float, default=5e-5)
    parser.add_argument("--lift_blend_lambda", type=float, default=0.1)
    parser.add_argument("--projected_residual_scale", type=float, default=0.05)
    parser.add_argument("--legacy_branch_scale", type=float, default=1.0)
    parser.add_argument("--free_branch_scale", type=float, default=1.0)
    parser.add_argument("--use_v_bc_projector", type=str2bool, default=False)
    parser.add_argument("--use_stem_conv", type=str2bool, default=False)
    parser.add_argument("--use_block_conv", type=str2bool, default=False)
    parser.add_argument("--use_tail_conv", type=str2bool, default=False)
    parser.add_argument("--use_delta_refiner", type=str2bool, default=False)
    parser.add_argument("--enforce_wall", type=str2bool, default=True)
    parser.add_argument("--use_unet_branch", type=str2bool, default=True)
    parser.add_argument("--unet_base_channels", type=int, default=20)
    parser.add_argument("--unet_kernel_size", type=int, default=3)
    parser.add_argument("--unet_y_padding_mode", type=str, default="replicate")
    parser.add_argument("--unet_scale", type=float, default=1.0)
    parser.add_argument("--unet_zero_init", type=str2bool, default=True)
    parser.add_argument(
        "--unet_bc_mode",
        type=str,
        default="component_rational_lift",
        choices=[
            "none",
            "identity",
            "off",
            "wall",
            "wall_mask",
            "no_slip",
            "legacy",
            "legacy_lift",
            "rational",
            "rational_lift",
            "component_rational",
            "component_rational_lift",
        ],
    )
    parser.add_argument("--unet_lift_target_y1", type=float, default=1e-4)
    parser.add_argument("--unet_lift_target_y1_tangent", type=float, default=1e-3)
    parser.add_argument("--unet_lift_target_y1_normal", type=float, default=5e-5)

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_iterations", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--pct_start", type=float, default=0.1)
    parser.add_argument("--div_factor", type=float, default=25.0)
    parser.add_argument("--final_div_factor", type=float, default=1.0e4)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--repeat_updates", type=int, default=10, help="number of student optimizer updates on the same sampled case")
    parser.add_argument("--save_last_checkpoint", type=str2bool, default=False)
    parser.add_argument(
        "--activation_checkpoint",
        type=str2bool,
        default=False,
        help="recompute student rollout forward activations during backward to reduce memory",
    )
    parser.add_argument("--train_rollout_steps", type=int, default=4, help="maximum autoregressive steps in dataset loss")
    parser.add_argument("--rollout_steps_min", type=int, default=1, help="minimum rollout horizon used in dataset training")
    parser.add_argument(
        "--randomize_rollout_steps",
        type=str2bool,
        default=True,
        help="sample dataset rollout horizon uniformly between rollout_steps_min and active maximum",
    )
    parser.add_argument(
        "--rollout_schedule",
        type=str,
        default="0:1,300:2,1000:4",
        help="dataset curriculum schedule like '0:1,300:2,1000:4'",
    )
    parser.add_argument(
        "--loss_step_power",
        type=float,
        default=2.0,
        help="positive values emphasize later autoregressive steps in dataset loss",
    )
    parser.add_argument(
        "--train_time_min",
        type=float,
        default=None,
        help="optional minimum physical start time for sampled dataset training windows",
    )
    parser.add_argument(
        "--train_time_max",
        type=float,
        default=None,
        help="optional maximum physical final time for sampled dataset training windows",
    )
    parser.add_argument(
        "--eval_time_min",
        type=float,
        default=None,
        help="optional minimum physical time for validation/test rollout evaluation",
    )
    parser.add_argument(
        "--eval_time_max",
        type=float,
        default=None,
        help="optional maximum physical time for validation/test rollout evaluation",
    )
    parser.add_argument(
        "--loss_mode",
        type=str,
        default="component_rel_rmse",
        choices=["global_rmse", "component_rmse", "component_rel_rmse", "component_delta_rel_rmse"],
        help=(
            "global_rmse keeps the old all-channel RMSE; component_rmse averages u/v/w RMSE; "
            "component_rel_rmse divides each component RMSE by its own target RMS before averaging; "
            "component_delta_rel_rmse divides by the true per-step component increment RMS."
        ),
    )
    parser.add_argument(
        "--component_loss_weights",
        type=str,
        default="1,1,1",
        help="comma-separated u,v,w weights used by component loss modes",
    )
    parser.add_argument(
        "--component_loss_scale_floor",
        type=float,
        default=1.0e-3,
        help="minimum target RMS scale in component_rel_rmse to avoid exploding tiny-component losses",
    )
    parser.add_argument(
        "--component_delta_loss_scale_floor",
        type=float,
        default=1.0e-3,
        help="minimum true increment RMS scale in component_delta_rel_rmse",
    )
    parser.add_argument(
        "--component_loss_eps",
        type=float,
        default=1.0e-12,
        help="epsilon inside root-MSE component loss",
    )
    parser.add_argument(
        "--monitor_metric",
        type=str,
        default="component_mean_final_err",
        choices=["global_final_err", "component_mean_final_err"],
        help="checkpoint selection metric; component_mean_final_err balances u/v/w final relative errors",
    )

    parser.add_argument("--rollout_dt", type=float, default=0.2, help="physical time covered by one student rollout")
    parser.add_argument("--teacher_rollout_dt", type=float, default=0.1, help="physical time covered by one teacher inference step")

    parser.add_argument("--re_range", type=str, default="[2000.0, 4000.0]", help="JSON list [Re_min, Re_max]")
    parser.add_argument("--ubulk_min", type=float, default=0.28)
    parser.add_argument("--ubulk_max", type=float, default=0.36)
    parser.add_argument("--pressure_grad", type=float, default=0.05)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--num_terms", type=int, default=12)
    parser.add_argument("--max_mode_x", type=int, default=4)
    parser.add_argument("--max_mode_y", type=int, default=4)
    parser.add_argument("--max_mode_z", type=int, default=4)
    parser.add_argument("--profile_kind", type=str, default="parabolic", choices=["parabolic", "powerlaw"])
    parser.add_argument("--modes_y_grf", type=int, default=4, help="legacy alias; max_mode_y takes precedence")
    parser.add_argument("--alpha", type=float, default=4.0)
    parser.add_argument("--tau", type=float, default=5.0)
    parser.add_argument("--sigma_psi", type=float, default=1.0)
    parser.add_argument("--sigma_phi", type=float, default=1.0)
    parser.add_argument("--perturb_scale", type=float, default=1.0)
    parser.add_argument("--target_perturb_rms", type=float, default=None)
    parser.add_argument("--target_perturb_ratio", type=float, default=0.08)

    defaults = json.loads((THIS_DIR / "config.json").read_text())
    for key in ("dataset_dir", "val_sample_path", "test_sample_path"):
        if defaults.get(key):
            defaults[key] = str(THIS_DIR.parent / defaults[key])
    if defaults.get("train_sample_paths"):
        defaults["train_sample_paths"] = [str(THIS_DIR.parent / p) for p in defaults["train_sample_paths"]]
    if defaults.get("extra_eval_cases_json"):
        defaults["extra_eval_cases_json"] = json.dumps({k: str(THIS_DIR.parent / p)
            for k, p in json.loads(defaults["extra_eval_cases_json"]).items()})
    parser.set_defaults(**defaults)
    cfg = parser.parse_args()
    cfg.re_range = parse_range(cfg.re_range)
    cfg.component_loss_weights = parse_component_weights(cfg.component_loss_weights)
    main(cfg)
