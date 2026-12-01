import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


def load(path):
    name = 'check_' + str(path).replace('/', '_').replace('.', '_')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_rk4(root):
    solve = load(root / 'nse3d/data/nse.py').navier_stokes_3d
    n = 12
    x = torch.arange(n, dtype=torch.float64) * (2 * math.pi / n)
    X, Y, Z = torch.meshgrid(x, x, x, indexing='ij')
    zero = torch.zeros(1, n, n, n, dtype=torch.float64)
    shear = torch.sin(Y)[None]
    errors = []
    for h in [0.2, 0.1, 0.05]:
        out, _, _, times = solve(shear, zero, zero, 1.1, 1.0, h, 1)
        err = torch.linalg.vector_norm(out[..., -1] - shear * math.exp(-1)) / torch.linalg.vector_norm(shear)
        errors.append(float(err))
        assert times[-1] == 1
    ratios = [errors[i] / errors[i+1] for i in range(2)]
    assert all(14 < r < 20 for r in ratios), (errors, ratios)
    out, _, _, times = solve(torch.ones_like(zero), zero, zero, 2.0, 0.73, 0.2, 7)
    assert torch.allclose(out[..., -1], torch.ones_like(zero) * math.exp(0.073), atol=2e-10)
    assert torch.allclose(times, torch.arange(1, 8, dtype=torch.float64) * (0.73 / 7))
    initial = (torch.sin(X)[None] * torch.cos(Y)[None] * torch.cos(Z)[None],
               -torch.cos(X)[None] * torch.sin(Y)[None] * torch.cos(Z)[None], zero)
    reference = solve(*initial, 0.05, 0.8, 0.00625, 1)
    errors_nonlinear = []
    for h in [0.1, 0.05, 0.025]:
        result = solve(*initial, 0.05, 0.8, h, 1)
        errors_nonlinear.append(float(torch.sqrt(sum((a[..., -1] - b[..., -1]).square().sum()
                                                     for a, b in zip(result[:3], reference[:3])))))
    ratios_nonlinear = [errors_nonlinear[i] / errors_nonlinear[i+1] for i in range(2)]
    assert all(12 < r < 20 for r in ratios_nonlinear), (errors_nonlinear, ratios_nonlinear)
    k = torch.fft.fftfreq(n, d=1/n, dtype=torch.float64)
    kx, ky, kz = torch.meshgrid(k, k, k, indexing='ij')
    hats = [torch.fft.fftn(a[..., -1], dim=(-3, -2, -1)) for a in reference[:3]]
    div = kx * hats[0] + ky * hats[1] + kz * hats[2]
    divergence = float(torch.linalg.vector_norm(div) / sum(torch.linalg.vector_norm(a) for a in hats))
    assert divergence < 1e-12, divergence
    print(json.dumps(dict(rk4_linear_ratios=ratios, rk4_nonlinear_ratios=ratios_nonlinear,
                          spectral_divergence=divergence, exact_frame_times=times.tolist())), flush=True)


def check_models(root, device):
    torch.manual_seed(7)
    n = 8
    x = torch.randn(1, n, n, n, 3, device=device) * 0.01
    p = torch.tensor([-3.0], device=device)
    for stage in ('pretrain', 'distillation', 'finetune'):
        mod = load(root / f'nse3d/{stage}/model.py')
        if stage == 'pretrain':
            model = mod.FFNO3d(K=2, modes=3, width=8, input_dim=4, n_layers=2).to(device)
        else:
            model = mod.FFNO3d_student(K=2, modes=3, width=8, n_layers=2).to(device)
        pred = model(x, p)
        loss = pred.square().mean()
        loss.backward()
        assert torch.isfinite(loss) and any(v.grad is not None for v in model.parameters())
        torch.optim.Adam(model.parameters(), lr=1e-4).step()
        print('PASS', f'nse3d/{stage}', tuple(pred.shape), float(loss), flush=True)
    x = torch.randn(1, 8, 8, 8, 3, device=device) * 0.01
    x[:, 0] = x[:, -1] = 0
    p = torch.tensor([[0.00025, 0.36, 0.05]], device=device)
    for stage in ('pretrain', 'distillation', 'finetune'):
        mod = load(root / f'channel3d/{stage}/model.py')
        klass = mod.ChannelFFNOTeacher if stage == 'pretrain' else mod.ChannelFFNOStudent
        kw = dict(ny=8, nx=8, nz=8, modes_x=3, modes_y=3, modes_z=3,
                  width=8, n_layers=2, output_steps=2 if stage == 'pretrain' else 1)
        if stage != 'pretrain':
            kw.update(unet_base_channels=4, enforce_wall=True)
        model = klass(**kw).to(device)
        pred = model(x, p)
        loss = pred.square().mean()
        loss.backward()
        assert torch.isfinite(loss) and any(v.grad is not None for v in model.parameters())
        torch.optim.Adam(model.parameters(), lr=1e-4).step()
        print('PASS', f'channel3d/{stage}', tuple(pred.shape), float(loss), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(2)
    for bench in ('nse3d', 'channel3d'):
        for stage in ('data', 'pretrain', 'distillation', 'finetune'):
            p = subprocess.run([sys.executable, str(root / bench / stage / 'main.py'), '--help'], capture_output=True, text=True)
            assert p.returncode == 0, p.stdout + p.stderr
            print('PASS CLI', bench, stage, flush=True)
    check_rk4(root)
    check_models(root, args.device)
    with tempfile.TemporaryDirectory(prefix='omnifluids_data_smoke_') as temp:
        p = subprocess.run([sys.executable, str(root / 'nse3d/data/main.py'), '--device', args.device,
            '--s', '8', '--sub', '2', '--N', '3', '--batch_size', '2', '--T', '0.1', '--dt', '0.03',
            '--record_ratio', '20', '--output_dir', temp, '--name', 'tiny'], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        u = torch.load(Path(temp) / 'dataset/data_tiny', weights_only=True)
        assert u.shape == (3, 4, 4, 4, 3, 3) and torch.isfinite(u).all() and u[-1].abs().max() > 0
        p = subprocess.run([sys.executable, str(root / 'channel3d/data/main.py'), '--device', args.device,
            '--ny', '8', '--nx', '8', '--nz', '8', '--N', '1', '--T', '0.002', '--dt', '0.001',
            '--record_steps', '2', '--max_mode_x', '2', '--max_mode_y', '2', '--max_mode_z', '2',
            '--dataset_dir', temp, '--log_dir', temp, '--name', 'tiny'], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        data = torch.load(Path(temp) / 'sample_tiny.pt', weights_only=False)['sample']['trajectory_true']
        assert torch.isfinite(data).all()
        print('PASS data generation, remainder batch, channel', tuple(data.shape), flush=True)
    print('ALL CHECKS PASSED', flush=True)
