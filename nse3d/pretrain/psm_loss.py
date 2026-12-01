import torch
import math
import numpy as np
EPS = 1e-7


def cross_product(a_x, a_y, a_z, b_x, b_y, b_z):
    """
    Computes the cross product in Fourier space, ensuring dimension compatibility
    for real-to-complex FFT output.
    """
    res_x = a_y * b_z - a_z * b_y
    res_y = a_z * b_x - a_x * b_z
    res_z = a_x * b_y - a_y * b_x
    return res_x, res_y, res_z


def PSM_NS_vorticity(v_x, v_y, v_z, visc, t_interval):
    # v_x.shape = [batch_size, s, s, s, T]
    s = v_x.size(1)
    dt = t_interval / (v_x.shape[-1] - 1)
    device = v_x.device
    visc = visc.reshape(-1, 1, 1, 1, 1)

    kx = torch.fft.fftfreq(s, d=1.0 / s, device=device).view(1, -1, 1, 1, 1)
    ky = torch.fft.fftfreq(s, d=1.0 / s, device=device).view(1, 1, -1, 1, 1)
    kz = torch.fft.rfftfreq(s, d=1.0 / s, device=device).view(1, 1, 1, -1, 1)
    k_squared = kx**2 + ky**2 + kz**2
    k_squared[k_squared == 0] = 1.0  # Avoid division by zero

    # Fourier transform of velocity
    v_x_fft = torch.fft.rfftn(v_x, dim=(1, 2, 3))
    v_y_fft = torch.fft.rfftn(v_y, dim=(1, 2, 3))
    v_z_fft = torch.fft.rfftn(v_z, dim=(1, 2, 3))

    k_max_dealias = 2.8 / 3.0 * (s // 2 + 1)
    dealias = ((torch.abs(kx) < k_max_dealias) & (torch.abs(ky) < k_max_dealias) & (torch.abs(kz) < k_max_dealias)).to(device)
    curl_x_fft, curl_y_fft, curl_z_fft = cross_product(1j * kx, 1j * ky, 1j * kz, v_x_fft, v_y_fft, v_z_fft)
    curl_x = torch.fft.irfftn(curl_x_fft, dim=(1, 2, 3))
    curl_y = torch.fft.irfftn(curl_y_fft, dim=(1, 2, 3))
    curl_z = torch.fft.irfftn(curl_z_fft, dim=(1, 2, 3))

    convection_x, convection_y, convection_z = cross_product(v_x, v_y, v_z, curl_x, curl_y, curl_z)
    convection_x_fft = torch.fft.rfftn(convection_x, dim=(1,2,3)) * dealias
    convection_y_fft = torch.fft.rfftn(convection_y, dim=(1,2,3)) * dealias
    convection_z_fft = torch.fft.rfftn(convection_z, dim=(1,2,3)) * dealias

    pressure_fft = (kx * convection_x_fft + ky * convection_y_fft + kz * convection_z_fft) / k_squared
    rhs_x_fft = convection_x_fft - visc * k_squared * v_x_fft - kx * pressure_fft + 0.1 * v_x_fft
    rhs_y_fft = convection_y_fft - visc * k_squared * v_y_fft - ky * pressure_fft + 0.1 * v_y_fft
    rhs_z_fft = convection_z_fft - visc * k_squared * v_z_fft - kz * pressure_fft + 0.1 * v_z_fft
    rhs_x = torch.fft.irfftn(rhs_x_fft, dim=(1,2,3))
    rhs_y = torch.fft.irfftn(rhs_y_fft, dim=(1,2,3))
    rhs_z = torch.fft.irfftn(rhs_z_fft, dim=(1,2,3))

    dv_x, dv_y, dv_z = v_x[..., 1:] - v_x[..., :-1], v_y[..., 1:] - v_y[..., :-1], v_z[..., 1:] - v_z[..., :-1]
    dv_x, dv_y, dv_z = dv_x / dt, dv_y / dt, dv_z / dt
    #Dv_x, Dv_y, Dv_z = dv_x - rhs_x[..., :-1], dv_y - rhs_y[..., :-1], dv_z - rhs_z[..., :-1]
    Dv_x, Dv_y, Dv_z = dv_x - 0.5*(rhs_x[..., :-1]+rhs_x[..., 1:]), dv_y - 0.5*(rhs_y[..., :-1]+rhs_y[..., 1:]), dv_z - 0.5*(rhs_z[..., :-1]+rhs_z[..., 1:])
    #Dv_x, Dv_y, Dv_z = dv_x - 0.5*(rhs_x[..., :-1]+rhs_x[..., 1:])*dt, dv_y - 0.5*(rhs_y[..., :-1]+rhs_y[..., 1:])*dt, dv_z - 0.5*(rhs_z[..., :-1]+rhs_z[..., 1:])*dt
    return Dv_x, Dv_y, Dv_z


def PSM_loss(u_x, u_y, u_z, visc, t_interval):
    Du_x, Du_y, Du_z = PSM_NS_vorticity(u_x, u_y, u_z, visc, t_interval)
    return torch.square(Du_x).mean().sqrt() + torch.square(Du_y).mean().sqrt() + torch.square(Du_z).mean().sqrt()
