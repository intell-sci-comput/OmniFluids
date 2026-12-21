from __future__ import annotations

import importlib.util
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
TEACHER_MODEL_PATH = (THIS_DIR.parent / "pretrain" / "model.py").resolve()
STUDENT_MODEL_PATH = (THIS_DIR.parent / "distillation" / "student_model.py").resolve()


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


teacher_mod = _load_module("channel3dv7_pretrain_teacher_model", TEACHER_MODEL_PATH)
student_mod = _load_module("channel3dv7_fnounet_student_model", STUDENT_MODEL_PATH)

ChannelFFNOTeacher = teacher_mod.ChannelFFNOTeacher
ChannelFFNOStudent = student_mod.ChannelFFNOTeacher
ChannelFFNOFinetune = ChannelFFNOStudent
