import torch
import math
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def navier_stokes_2d(w0, f, visc, T, delta_t=1e-4, record_steps=1):

    N = w0.size()[-1]

    k_max = math.floor(N/2.0)

    steps = math.ceil(T/delta_t)

    w_h = torch.fft.rfft2(w0)

    f_h = torch.fft.rfft2(f)

    if len(f_h.size()) < len(w_h.size()):
        f_h = torch.unsqueeze(f_h, 0)

    record_time = math.floor(steps/record_steps)

    k_y = torch.cat((torch.arange(start=0, end=k_max, step=1, device=w0.device), torch.arange(start=-k_max, end=0, step=1, device=w0.device)), 0).repeat(N,1)

    k_x = k_y.transpose(0,1)

    k_x = k_x[..., :k_max + 1]
    k_y = k_y[..., :k_max + 1]

    lap = k_x**2 + k_y**2
    lap[0,0] = 1.0

    dealias = torch.unsqueeze(torch.logical_and(torch.abs(k_y) <= (2.0/3.0)*k_max, torch.abs(k_x) <= (2.0/3.0)*k_max).float(), 0)

    sol = torch.zeros(*w0.size(), record_steps)
    sol_t = torch.zeros(record_steps)

    c = 0

    t = 0.0
    for j in range(steps):

        psi_h = w_h / lap

        q = k_y * 1j * psi_h
        q = torch.fft.irfft2(q, s=(N, N))

        v = - k_x * 1j * psi_h
        v = torch.fft.irfft2(v, s=(N, N))

        w_x = k_x * 1j * w_h
        w_x = torch.fft.irfft2(w_x, s=(N, N))

        w_y = k_y * 1j * w_h
        w_y = torch.fft.irfft2(w_y, s=(N, N))

        F_h = torch.fft.rfft2(q*w_x + v*w_y)

        F_h = dealias* F_h

        w_h = (-delta_t*F_h + delta_t*f_h + (1.0 - 0.5*delta_t*visc.reshape(-1, 1, 1)*lap[None,...])*w_h)/(1.0 + 0.5*delta_t*visc.reshape(-1, 1, 1)*lap[None,...])

        t += delta_t

        if (j+1) % record_time == 0:

            w = torch.fft.irfft2(w_h, s=(N, N))

            sol[...,c] = w.to('cpu')
            sol_t[c] = t

            c += 1
            print(t, w.max())
    return sol, sol_t
