from __future__ import annotations

import importlib.util
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent


def _load_local_module(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, THIS_DIR / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load local module {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    from .model_lift_family import ChannelFFNOFinetune, ChannelFFNOTeacher
except ImportError:
    _mod = _load_local_module("channel3dv7_pretrain_teacher_lift_family_model", "model_lift_family.py")
    ChannelFFNOTeacher = _mod.ChannelFFNOTeacher
    ChannelFFNOFinetune = _mod.ChannelFFNOFinetune
