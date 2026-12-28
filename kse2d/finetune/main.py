import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch

from model import Student2D
from tools import param_flops, parse_filename, setup_seed
from train import train

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main(cfg):
    Path("model").mkdir(exist_ok=True)
    (Path("log") / f"log_{cfg.file_name}").mkdir(parents=True, exist_ok=True)
    setup_seed(cfg.seed)

    model_path = cfg.model_path
    parse_filename(cfg, model_path)
    net = Student2D(s=cfg.size, K=cfg.K, modes=cfg.modes, width=cfg.width, n_layers=cfg.n_layers).to(
        cfg.device
    )
    net.load_state_dict(torch.load(model_path, map_location=cfg.device, weights_only=True), strict=True)

    timestring = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    cfg.model_name = f'net-seed-{cfg.seed}-K-{cfg.K}-modes-{cfg.modes}-width-{cfg.width}-n_layers-{cfg.n_layers}-size-{cfg.size}-{timestring}'
    logfile = f'log/log_{cfg.file_name}/log-seed-{cfg.seed}-rollout_DT-{cfg.rollout_DT}-lr-{cfg.lr}-K-{cfg.K}-modes-{cfg.modes}-width-{cfg.width}-n_layers-{cfg.n_layers}-size-{cfg.size}-{timestring}.csv'
    sys.stdout = open(logfile, 'x')
    print('--------args----------')
    for k in list(vars(cfg).keys()):
        print('%s: %s' % (k, vars(cfg)[k]))
    print('--------args----------\n')
    param_flops(net)
    train(cfg, net)
    sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='kse2d finetune')

    parser.add_argument('--model_path', type=str, required=True)

    parser.add_argument(
        '--data_root',
        '--data_path',
        dest='data_path',
        default=str(Path(__file__).resolve().parents[2] / 'data'),
    )

    parser.add_argument('--file_name', type=str, default='')

    parser.add_argument('--data_name', default='Alpha1_Beta1')

    parser.add_argument('--device', type=str, default='cuda:0')

    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--modes', type=int, default=16)

    parser.add_argument('--width', type=int, default=64)

    parser.add_argument('--n_layers', type=int, default=8)

    parser.add_argument('--size', type=int, default=32)

    parser.add_argument('--model_name', type=str, default='')

    parser.add_argument('--K', type=int, default=4)

    parser.add_argument('--batch_size', type=int, default=10)

    parser.add_argument('--rollout_DT', type=float, default=1.0)

    parser.add_argument('--lr', type=float, default=0.0002)

    parser.add_argument('--weight_decay', type=float, default=0.00)

    parser.add_argument('--num_iterations', type=int, default=1000)

    parser.add_argument('--num_train', type=int, default=2)

    cfg = parser.parse_args()
    cfg.file_name = cfg.file_name or cfg.data_name
    main(cfg)
