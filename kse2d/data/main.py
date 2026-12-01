import argparse
import json
import math
import os
from pathlib import Path
from generate_data import generate_ks_data


def main():
    parser = argparse.ArgumentParser(description='2D KSE data generation')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--mode', choices=['train', 'val', 'test'], default='train')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--s', type=int, default=128)
    parser.add_argument('--sub', type=int, default=1)
    parser.add_argument('--N', type=int)
    parser.add_argument('--T', type=float, default=5.0)
    parser.add_argument('--dt', type=float, default=1e-5)
    parser.add_argument('--record_ratio', type=int, default=10)
    parser.add_argument('--param1', type=json.loads, default=[0.1, 0.5])
    parser.add_argument('--param2', type=json.loads, default=[0.1, 0.5])
    parser.add_argument('--name', help='Default: mode plus parameter suffix.')
    parser.add_argument('--output_dir', default='.')
    cfg = parser.parse_args()
    cfg.N = cfg.N if cfg.N is not None else {'train': 2, 'val': 2, 'test': 10}[cfg.mode]
    cfg.seed = cfg.seed if cfg.seed is not None else {'train': 0, 'val': 2, 'test': 1}[cfg.mode]
    for param in (cfg.param1, cfg.param2):
        if not isinstance(param, list) or len(param) != 2 or not 0 < param[0] <= param[1]:
            parser.error('Parameters must be ordered positive JSON pairs.')
    if cfg.N < 1 or cfg.s < 4 or cfg.s % 2 or cfg.sub < 1 or cfg.s % cfg.sub:
        parser.error('Use positive N, an even grid s >= 4 and a sub factor dividing s.')
    if min(cfg.T, cfg.dt, cfg.record_ratio) <= 0:
        parser.error('T, dt and record_ratio must be positive.')
    steps, frames = cfg.T / cfg.dt, cfg.T * cfg.record_ratio
    if not math.isclose(steps, round(steps), abs_tol=1e-7) or not math.isclose(frames, round(frames), abs_tol=1e-7):
        parser.error('T/dt and T*record_ratio must be integers for this legacy solver.')
    if round(frames) < 1 or math.ceil(steps) % round(frames):
        parser.error('Solver steps must be divisible by the number of output intervals.')
    if cfg.name is None:
        fixed = cfg.param1[0] == cfg.param1[1] and cfg.param2[0] == cfg.param2[1]
        cfg.name = cfg.mode + (f'_{cfg.param1[0]:g}_{cfg.param2[0]:g}' if fixed else '_multi')
    if not cfg.name or Path(cfg.name).name != cfg.name or cfg.name in ('.', '..'):
        parser.error('--name must be a plain filename, not a path.')
    destination = Path(cfg.output_dir).expanduser().resolve()
    files = [destination/'dataset'/cfg.name, destination/'dataset'/f'param_{cfg.name}', destination/'log'/f'cfg_{cfg.name}.txt']
    if any(p.exists() for p in files):
        parser.error('Output already exists. Choose a new --name or --output_dir.')
    destination.mkdir(parents=True, exist_ok=True)
    os.chdir(destination)
    Path('log').mkdir(exist_ok=True)
    with files[-1].open('x', encoding='utf8') as f:
        json.dump(vars(cfg), f, indent=2)
    generate_ks_data(cfg)


if __name__ == '__main__':
    main()
