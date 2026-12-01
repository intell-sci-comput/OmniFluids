import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from nse import navier_stokes_3d
from sampler import Init_generation


def generate_ns_data(cfg):
    if cfg.s < 4 or cfg.s % 2 or cfg.sub < 1 or cfg.s % cfg.sub:
        raise ValueError('s must be even and divisible by sub')
    if cfg.N < 1 or cfg.batch_size < 1 or cfg.record_ratio < 1:
        raise ValueError('N, batch_size, and record_ratio must be positive')
    records = round(cfg.T * cfg.record_ratio)
    if records < 1 or not math.isclose(records, cfg.T * cfg.record_ratio):
        raise ValueError('T * record_ratio must be a positive integer')
    if len(cfg.re) != 2 or not 0 < cfg.re[0] <= cfg.re[1]:
        raise ValueError('re must contain two ordered positive Reynolds numbers')
    if Path(cfg.name).name != cfg.name:
        raise ValueError('name must be a filename, not a path')
    root = Path(cfg.output_dir).expanduser().resolve()
    files = [root / 'dataset' / f'{prefix}_{cfg.name}' for prefix in ('data', 'visc', 'time')]
    config_file = root / 'log' / f'cfg_{cfg.name}.txt'
    if any(p.exists() for p in files + [config_file]):
        raise FileExistsError('This dataset name already exists; choose a new --name or --output_dir')
    for p in files + [config_file]:
        p.parent.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    sampler = Init_generation(cfg.s, device=cfg.device)
    n = cfg.s // cfg.sub
    u = torch.empty(cfg.N, n, n, n, records + 1, 3)
    params = torch.empty(cfg.N)
    lo, hi = map(math.log10, cfg.re)
    for start in range(0, cfg.N, cfg.batch_size):
        batch = min(cfg.batch_size, cfg.N - start)
        initial = sampler.get_divergence_free_field(batch)
        lognu = -lo - (hi - lo) * torch.rand(batch, device=cfg.device)
        *sol, times = navier_stokes_3d(*initial, 10 ** lognu, cfg.T, cfg.dt, records)
        u[start:start + batch, ..., 0, :] = torch.stack(
            [x[:, ::cfg.sub, ::cfg.sub, ::cfg.sub].cpu() for x in initial], dim=-1)
        u[start:start + batch, ..., 1:, :] = torch.stack(
            [x[:, ::cfg.sub, ::cfg.sub, ::cfg.sub, :] for x in sol], dim=-1)
        params[start:start + batch] = lognu.cpu()
        print(f'{start + batch}/{cfg.N} trajectories', flush=True)
    torch.save(u, files[0])
    torch.save(params, files[1])
    torch.save(torch.cat((torch.zeros(1, dtype=times.dtype), times)), files[2])
    config_file.write_text(json.dumps(vars(cfg), indent=2) + '\n')
    print(files[0])
