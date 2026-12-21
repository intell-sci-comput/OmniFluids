import argparse
import importlib.util
import json
from pathlib import Path
import torch


def main():
    p = argparse.ArgumentParser(description='Periodic student evaluation')
    p.add_argument('--benchmark', choices=['kse2d', 'nse2d', 'nse3d'], required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data_root', type=Path, required=True)
    p.add_argument('--data_name', required=True, help='Suffix: _1_1 (KSE), 4000 (2D NSE), _3000 (3D NSE)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--rollout_dt', type=float, default=1.0)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.batch_size < 1 or a.rollout_dt <= 0:
        p.error('batch_size and rollout_dt must be positive.')
    if a.output.exists():
        p.error('Output exists; choose a new output file.')
    root = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location('student', root/a.benchmark/'finetune/model.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    presets = {'kse2d': dict(s=32, K=4, modes=16, width=64, n_layers=8),
               'nse2d': dict(s=128, K=4, modes=64, width=80, n_layers=12),
               'nse3d': dict(K=8, modes=32, width=80, n_layers=6)}
    net = (mod.FFNO3d_student if a.benchmark == 'nse3d' else mod.Student2D)(**presets[a.benchmark])
    net.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True), strict=True)
    net.to(a.device).eval()
    cfg = json.loads((a.data_root/'log'/f'cfg_test{a.data_name}.txt').read_text())
    prefix, pprefix = ('', 'param_') if a.benchmark == 'kse2d' else ('data_', 'visc_' if a.benchmark == 'nse3d' else 'f_')
    ref = torch.load(a.data_root/'dataset'/f'{prefix}test{a.data_name}', map_location='cpu', weights_only=True).float()
    par = torch.load(a.data_root/'dataset'/f'{pprefix}test{a.data_name}', map_location='cpu', weights_only=True).float()
    size = 32 if a.benchmark == 'kse2d' else 128
    dims = 3 if a.benchmark == 'nse3d' else 2
    if any(ref.shape[j] % size for j in range(1, dims+1)) or ref.shape[0] != par.shape[0]:
        raise ValueError('Data dimensions do not match the selected checkpoint profile.')
    spatial = [slice(None)] + [slice(None, None, ref.shape[j]//size) for j in range(1, dims+1)]
    ref = ref[tuple(spatial)]
    if a.benchmark == 'nse2d':
        par = par[tuple(spatial)]
    stride = a.rollout_dt * cfg['record_ratio']
    steps = cfg['T'] / a.rollout_dt
    if abs(stride-round(stride)) > 1e-8 or abs(steps-round(steps)) > 1e-8:
        raise ValueError('Forecast times must coincide with stored reference frames.')
    stride, steps = round(stride), round(steps)
    time_axis = -2 if dims == 3 else -1
    if ref.shape[time_axis] <= steps*stride:
        raise ValueError('Reference does not contain the complete forecast horizon.')
    errors, correlations = [], []
    with torch.inference_mode():
        for start in range(0, ref.shape[0], a.batch_size):
            r = ref[start:start+a.batch_size].to(a.device)
            prm = par[start:start+a.batch_size].to(a.device)
            state = r[..., 0, :] if dims == 3 else r[..., 0:1]
            err, cor = [], []
            for t in range(1, steps+1):
                out = net(state, prm)
                state = out[..., -1] if dims == 3 else out[..., -1:]
                target = r[..., t*stride, :] if dims == 3 else r[..., t*stride:t*stride+1]
                x, y = state.flatten(1), target.flatten(1)
                ynorm = y.norm(dim=1)
                xc, yc = x-x.mean(1, keepdim=True), y-y.mean(1, keepdim=True)
                denom = xc.norm(dim=1)*yc.norm(dim=1)
                if not torch.isfinite(x).all() or (ynorm == 0).any() or (denom == 0).any():
                    raise ValueError('Non-finite prediction or undefined error/correlation.')
                err.append(((x-y).norm(dim=1)/ynorm).cpu())
                cor.append(((xc*yc).sum(1)/denom).cpu())
            errors.append(torch.stack(err, 1))
            correlations.append(torch.stack(cor, 1))
    e, c = torch.cat(errors), torch.cat(correlations)
    result = {'benchmark': a.benchmark, 'data_name': a.data_name,
              'forecast_times': [a.rollout_dt*t for t in range(1, steps+1)],
              'n_test_trajectories': len(e), 'relative_l2_by_trajectory_time': e.tolist(),
              'correlation_by_trajectory_time': c.tolist(),
              'rollout_mean_relative_l2': e.mean().item(),
              'terminal_relative_l2': e[:, -1].mean().item(),
              'mean_correlation_by_time': c.mean(0).tolist(),
              'definition': 'Flatten spatial/component dimensions per trajectory; average noninitial forecast times, then trajectories.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k,v in result.items() if k in ['benchmark','n_test_trajectories','rollout_mean_relative_l2','terminal_relative_l2']}, indent=2))


if __name__ == '__main__':
    main()
