import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import torch

from model import OmniFluids2D, Student2D
from tools import setup_seed
from train import train

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main(cfg):
    Path("model").mkdir(exist_ok=True)
    (Path("log") / f"log_{cfg.file_name}").mkdir(parents=True, exist_ok=True)
    setup_seed(cfg.seed)

    model_path = cfg.model_path
    filename = os.path.basename(model_path)

    pattern = r"K-(\d+)-modes-(\d+)-width-(\d+)-n_layers-(\d+)-output_dim-(\d+)-size-(\d+)"
    match = re.search(pattern, filename)
    if match:
        K = int(match.group(1))
        modes = int(match.group(2))
        width = int(match.group(3))
        n_layers = int(match.group(4))
        output_dim = int(match.group(5))
        s = int(match.group(6))
    else:
        raise ValueError(f"Cannot parse parameters from {filename}")

    net_t = OmniFluids2D(s=s, K=K, modes=modes, width=width, output_dim=output_dim, n_layers=n_layers).to(
        cfg.device
    )

    net_t.load_state_dict(torch.load(model_path, map_location=cfg.device, weights_only=True), strict=True)

    net_s = Student2D(
        s=cfg.student_size, K=cfg.K, modes=cfg.modes, width=cfg.width, n_layers=cfg.n_layers
    ).to(cfg.device)

    timestring = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    cfg.model_name = f'net-seed-{cfg.seed}-K-{cfg.K}-modes-{cfg.modes}-width-{cfg.width}-n_layers-{cfg.n_layers}-size-{cfg.student_size}-{timestring}'
    logfile = f'log/log_{cfg.file_name}/log-seed-{cfg.seed}-rollout_DT-{cfg.rollout_DT}-lr-{cfg.lr}-K-{cfg.K}-modes-{cfg.modes}-width-{cfg.width}-n_layers-{cfg.n_layers}-size-{cfg.student_size}-{timestring}.csv'
    sys.stdout = open(logfile, 'x')
    print('--------args----------')
    for k in list(vars(cfg).keys()):
        print('%s: %s' % (k, vars(cfg)[k]))
    print('--------args----------\n')
    train(cfg, net_t, net_s)
    sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='nse2d distillation')

    parser.add_argument(
        '--data_root',
        '--data_path',
        dest='data_path',
        default=str(Path(__file__).resolve().parents[2] / 'data'),
    )

    parser.add_argument('--model_path', type=str, required=True)

    parser.add_argument('--file_name', type=str, default='')

    parser.add_argument('--data_name', default='Multi')

    parser.add_argument('--device', type=str, default='cuda:0')

    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--modes', type=int, default=64)

    parser.add_argument('--width', type=int, default=80)

    parser.add_argument('--n_layers', type=int, default=12)

    parser.add_argument('--output_dim', type=int, default=50)

    parser.add_argument('--size', type=int, default=256)

    parser.add_argument('--student_size', type=int, default=128)

    parser.add_argument('--model_name', type=str, default='')

    parser.add_argument('--K', type=int, default=4)

    parser.add_argument('--batch_size', type=int, default=10)

    parser.add_argument('--rollout_DT', type=float, default=1.0)

    parser.add_argument('--rollout_DT_teacher', type=float, default=0.2)

    parser.add_argument('--lr', type=float, default=0.002)

    parser.add_argument('--weight_decay', type=float, default=0.00)

    parser.add_argument('--num_iterations', type=int, default=2000)

    cfg = parser.parse_args()
    cfg.file_name = cfg.file_name or cfg.data_name
    main(cfg)
