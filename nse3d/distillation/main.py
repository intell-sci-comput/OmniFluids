import argparse
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import torch

from model import FFNO3d, FFNO3d_student
from tools import param_flops, setup_seed
from train import train

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Teacher-to-student distillation for periodic 3D NSE')
    parser.add_argument(
        '--data_root',
        '--data_path',
        dest='data_path',
        default=str(Path(__file__).resolve().parents[2] / 'data'),
    )
    parser.add_argument('--teacher_checkpoint', required=True)
    parser.add_argument('--data_name', default='Multi')
    parser.add_argument('--file_name', default='search_param')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--device_test', default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--modes', type=int, default=32)
    parser.add_argument('--width', type=int, default=60)
    parser.add_argument('--n_layers', type=int, default=6)
    parser.add_argument('--input_dim', type=int, default=25)
    parser.add_argument('--teacher_modes', type=int, default=64)
    parser.add_argument('--teacher_width', type=int, default=60)
    parser.add_argument('--teacher_n_layers', type=int, default=6)
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--student_size', type=int, default=128)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--T', type=float, default=10.0)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--rollout_DT_teacher', type=float, default=0.5)
    parser.add_argument('--rollout_DT', type=float, default=1.0)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--num_iterations', type=int, default=2000)
    cfg = parser.parse_args()
    cfg.device_test = cfg.device_test or cfg.device
    setup_seed(cfg.seed)
    torch.set_num_threads(4)
    teacher = FFNO3d(
        K=cfg.K,
        T=cfg.T,
        modes=cfg.teacher_modes,
        width=cfg.teacher_width,
        input_dim=cfg.input_dim,
        n_layers=cfg.teacher_n_layers,
    ).to(cfg.device)
    teacher.load_state_dict(torch.load(cfg.teacher_checkpoint, map_location=cfg.device, weights_only=True))
    student = FFNO3d_student(K=cfg.K, T=cfg.T, modes=cfg.modes, width=cfg.width, n_layers=cfg.n_layers).to(
        cfg.device
    )
    stamp = datetime.now().strftime('%m_%d_%H_%M_%S_%f')
    cfg.model_name = f'net-seed-{cfg.seed}-K-{cfg.K}-modes-{cfg.modes}-width-{cfg.width}-n_layers-{cfg.n_layers}-input_dim-{cfg.input_dim}-size-{cfg.student_size}-{stamp}'
    Path('model').mkdir(exist_ok=True)
    log = Path('log') / f'log_{cfg.file_name}'
    log.mkdir(parents=True, exist_ok=True)
    print(f'Log: {log / (cfg.model_name + ".csv")}')
    with (log / (cfg.model_name + '.csv')).open('x') as stream, redirect_stdout(stream):
        for key, value in vars(cfg).items():
            print(f'{key}: {value}')
        param_flops(student)
        train(cfg, teacher, student)
