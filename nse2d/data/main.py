import argparse
import json
import math
import os
from pathlib import Path
from generate_data import generate_ns_data


def main():
    parser = argparse.ArgumentParser(description='2D NSE data generation')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--s', type=int, default=1024)
    parser.add_argument('--sub', type=int, default=4)
    parser.add_argument('--max_frequency', type=int, default=10)
    parser.add_argument('--amplitude', type=float, default=0.5)
    parser.add_argument('--N', type=int, default=10)
    parser.add_argument('--re', type=json.loads, default=[500, 2500])
    parser.add_argument('--name', required=True)
    parser.add_argument('--T', type=float, default=10.0)
    parser.add_argument('--dt', type=float, default=1e-4)
    parser.add_argument('--record_ratio', type=int, default=10)
    parser.add_argument('--output_dir', default='.')
    cfg = parser.parse_args()
    if cfg.N < 1 or cfg.s < 4 or cfg.s % 2 or cfg.sub < 1 or cfg.s % cfg.sub:
        parser.error('Use positive N, an even grid s >= 4 and a sub factor dividing s.')
    if not isinstance(cfg.re, list) or len(cfg.re) != 2 or not 0 < cfg.re[0] <= cfg.re[1]:
        parser.error('--re must be an ordered positive JSON pair.')
    if min(cfg.T, cfg.dt, cfg.record_ratio) <= 0:
        parser.error('T, dt and record_ratio must be positive.')
    steps, frames = cfg.T / cfg.dt, cfg.T * cfg.record_ratio
    if not math.isclose(steps, round(steps), abs_tol=1e-7) or not math.isclose(frames, round(frames), abs_tol=1e-7):
        parser.error('T/dt and T*record_ratio must be integers for this legacy solver.')
    if round(frames) < 1 or math.ceil(steps) % round(frames):
        parser.error('The number of solver steps must be divisible by the number of output intervals.')
    if not cfg.name or Path(cfg.name).name != cfg.name or cfg.name in ('.', '..'):
        parser.error('--name must be a plain filename, not a path.')
    destination = Path(cfg.output_dir).expanduser().resolve()
    files = [destination/'dataset'/f'data_{cfg.name}', destination/'dataset'/f'f_{cfg.name}', destination/'log'/f'cfg_{cfg.name}.txt']
    if any(p.exists() for p in files):
        parser.error('Output already exists. Choose a new --name or --output_dir.')
    destination.mkdir(parents=True, exist_ok=True)
    os.chdir(destination)
    Path('log').mkdir(exist_ok=True)
    with files[-1].open('x', encoding='utf8') as f:
        json.dump(vars(cfg), f, indent=2)
    generate_ns_data(cfg)


if __name__ == '__main__':
    main()
