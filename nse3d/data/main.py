import argparse
import json
from pathlib import Path

from generate_data import generate_ns_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate periodic 3D NSE velocity trajectories')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--s', type=int, default=512)
    parser.add_argument('--sub', type=int, default=4)
    parser.add_argument('--N', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--re', type=json.loads, default='[500, 2500]')
    parser.add_argument('--name', default='test_multi')
    parser.add_argument('--T', type=float, default=10.0)
    parser.add_argument('--dt', type=float, default=0.001)
    parser.add_argument('--record_ratio', type=int, default=10)
    parser.add_argument('--output_dir', default=str(Path(__file__).resolve().parent))
    generate_ns_data(parser.parse_args())
