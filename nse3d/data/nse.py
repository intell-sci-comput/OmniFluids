import math

import torch


@torch.no_grad()
def navier_stokes_3d(velocity_x, velocity_y, velocity_z, visc, T,
                    delta_t=1e-4, record_steps=1):
    if not math.isfinite(T) or not math.isfinite(delta_t) or T <= 0 or delta_t <= 0:
        raise ValueError('T and delta_t must be finite and positive')
    if isinstance(record_steps, bool) or int(record_steps) != record_steps or record_steps < 1:
        raise ValueError('record_steps must be a positive integer')
    record_steps = int(record_steps)
    fields = (velocity_x, velocity_y, velocity_z)
    shape = velocity_x.shape
    if len(shape) != 4 or len(set(shape[1:])) != 1:
        raise ValueError('Velocity fields must have shape (batch, N, N, N)')
    if any(u.shape != shape or u.dtype != velocity_x.dtype or u.device != velocity_x.device for u in fields):
        raise ValueError('Velocity fields must have matching shapes, dtypes, and devices')
    device, dtype = velocity_x.device, velocity_x.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError('Use float32 or float64 velocity fields')
    s = shape[-1]
    visc = torch.as_tensor(visc, device=device, dtype=dtype).reshape(-1, 1, 1, 1)
    if visc.shape[0] not in (1, shape[0]) or not torch.isfinite(visc).all() or (visc < 0).any():
        raise ValueError('Viscosity must be finite, nonnegative, and scalar or batch-sized')
    kx = torch.fft.fftfreq(s, d=1 / s, device=device, dtype=dtype).view(1, -1, 1, 1)
    ky = torch.fft.fftfreq(s, d=1 / s, device=device, dtype=dtype).view(1, 1, -1, 1)
    kz = torch.fft.rfftfreq(s, d=1 / s, device=device, dtype=dtype).view(1, 1, 1, -1)
    k2 = kx.square() + ky.square() + kz.square()
    k2_safe = k2.masked_fill(k2 == 0, 1)
    cutoff = 2 / 3 * (s // 2 + 1)
    dealias = (kx.abs() < cutoff) & (ky.abs() < cutoff) & (kz.abs() < cutoff)

    def fft(u):
        return torch.fft.rfftn(u, dim=(-3, -2, -1))

    def ifft(u):
        return torch.fft.irfftn(u, s=(s, s, s), dim=(-3, -2, -1))

    def rhs(state):
        ux_hat, uy_hat, uz_hat = state
        ux, uy, uz = (ifft(u) for u in state)
        wx = ifft(1j * (ky * uz_hat - kz * uy_hat))
        wy = ifft(1j * (kz * ux_hat - kx * uz_hat))
        wz = ifft(1j * (kx * uy_hat - ky * ux_hat))
        cx = fft(uy * wz - uz * wy) * dealias
        cy = fft(uz * wx - ux * wz) * dealias
        cz = fft(ux * wy - uy * wx) * dealias
        pressure = (kx * cx + ky * cy + kz * cz) / k2_safe
        return tuple(c - k * pressure + (0.1 - visc * k2) * u
                     for c, k, u in zip((cx, cy, cz), (kx, ky, kz), state))

    state = tuple(fft(u) for u in fields)
    solution = tuple(torch.empty(*shape, record_steps, dtype=dtype, device='cpu') for _ in range(3))
    times = torch.arange(1, record_steps + 1, dtype=torch.float64) * (T / record_steps)
    interval = T / record_steps
    nsteps = max(1, math.ceil(interval / delta_t))
    h = interval / nsteps
    for frame in range(record_steps):
        for _ in range(nsteps):
            k1 = rhs(state)
            k2_stage = rhs(tuple(u + h * k / 2 for u, k in zip(state, k1)))
            k3 = rhs(tuple(u + h * k / 2 for u, k in zip(state, k2_stage)))
            k4 = rhs(tuple(u + h * k for u, k in zip(state, k3)))
            state = tuple(u + h / 6 * (a + 2 * b + 2 * c + d)
                          for u, a, b, c, d in zip(state, k1, k2_stage, k3, k4))
        for result, u_hat in zip(solution, state):
            u = ifft(u_hat)
            if not torch.isfinite(u).all():
                raise FloatingPointError(f'Non-finite velocity at t={times[frame].item():.12g}')
            result[..., frame] = u.cpu()
    return *solution, times
