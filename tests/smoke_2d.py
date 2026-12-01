import argparse
import ast
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import torch


def load(path):
    spec = importlib.util.spec_from_file_location('check_' + '_'.join(path.parts[-3:]).replace('.', '_'), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(command):
    proc = subprocess.run(command, capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    torch.set_num_threads(2)
    for p in root.rglob('*.py'):
        ast.parse(p.read_text(encoding='utf8'), filename=str(p))
    print('PASS syntax: all Python files', flush=True)
    for bench in ('kse2d', 'nse2d'):
        for stage in ('data', 'pretrain', 'distillation', 'finetune'):
            run([sys.executable, str(root/bench/stage/'main.py'), '--help'])
            print('PASS CLI', bench, stage, flush=True)
        for stage in ('pretrain', 'distillation', 'finetune'):
            mod = load(root/bench/stage/'model.py')
            cls = mod.OmniFluids2D if stage == 'pretrain' else mod.Student2D
            net = cls(s=16, K=2, modes=4, width=8, n_layers=2, output_dim=4)
            x = torch.randn(1, 16, 16, 1) * .01
            param = torch.tensor([[1., 1.]]) if bench == 'kse2d' else torch.randn(1, 16, 16, 2)
            pred = net(x, param)
            loss = pred.square().mean()
            loss.backward()
            assert torch.isfinite(loss)
            torch.optim.Adam(net.parameters(), lr=1e-4).step()
            print('PASS model', bench, stage, tuple(pred.shape), flush=True)
        with tempfile.TemporaryDirectory(prefix='omnifluids_2d_') as tmp:
            n = 101 if bench == 'kse2d' else 21
            cmd = [sys.executable, str(root/bench/'data/main.py'), '--device', 'cpu', '--s', '16', '--sub', '1', '--N', str(n), '--T', '0.02', '--dt', '0.001', '--record_ratio', '100', '--name', 'tiny', '--output_dir', tmp]
            if bench == 'nse2d':
                cmd += ['--max_frequency', '2']
            run(cmd)
            name = 'tiny' if bench == 'kse2d' else 'data_tiny'
            arr = torch.load(Path(tmp)/'dataset'/name, weights_only=True)
            assert arr.shape == (n, 16, 16, 3) and torch.isfinite(arr).all()
            assert arr[-1].abs().max() > 0
            again = subprocess.run(cmd, capture_output=True, text=True)
            assert again.returncode != 0 and 'already exists' in again.stderr
            print('PASS remainder and no-overwrite', bench, tuple(arr.shape), flush=True)
    print('ALL 2D CHECKS PASSED', flush=True)
