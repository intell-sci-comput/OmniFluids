import math

import torch


def _cheb_diff_matrix(n, device=None, dtype=torch.float32):
    if n < 2:
        raise ValueError("n must be >= 2")
    k = torch.arange(n, device=device, dtype=dtype)
    y = torch.cos(math.pi * k / (n - 1))
    c = torch.ones(n, device=device, dtype=dtype)
    c[0] = 2.0
    c[-1] = 2.0
    sign = torch.ones(n, device=device, dtype=dtype)
    sign[1::2] = -1.0
    c = c * sign
    Y = y.unsqueeze(1)
    dY = Y - Y.transpose(0, 1)
    I = torch.eye(n, device=device, dtype=dtype)
    D = (c.unsqueeze(1) / c.unsqueeze(0)) / (dY + I)
    D = D - torch.diag(torch.sum(D, dim=1))
    return y, D


def _dy(field, D1):
    # field: [B, Ny, Nx, Nz]
    b, ny = field.shape[0], field.shape[1]
    x = field.reshape(b, ny, -1)
    out = torch.einsum('ij,bjk->bik', D1.to(field.device, field.dtype), x)
    return out.reshape(field.shape)


def _dx(field, kx):
    fhat = torch.fft.fft(field, dim=2, norm='ortho')
    return torch.fft.ifft(1j * kx.view(1, 1, -1, 1) * fhat, dim=2, norm='ortho').real


def _dz(field, kz):
    fhat = torch.fft.fft(field, dim=3, norm='ortho')
    return torch.fft.ifft(1j * kz.view(1, 1, 1, -1) * fhat, dim=3, norm='ortho').real


def _curl(ux, uy, uz, D1, kx, kz):
    wx = _dy(uz, D1) - _dz(uy, kz)
    wy = _dz(ux, kz) - _dx(uz, kx)
    wz = _dx(uy, kx) - _dy(ux, D1)
    return wx, wy, wz


def _divergence(ux, uy, uz, D1, kx, kz):
    return _dx(ux, kx) + _dy(uy, D1) + _dz(uz, kz)


def _zero_walls(ux, uy, uz):
    ux[:, 0, ...] = 0.0
    ux[:, -1, ...] = 0.0
    uy[:, 0, ...] = 0.0
    uy[:, -1, ...] = 0.0
    uz[:, 0, ...] = 0.0
    uz[:, -1, ...] = 0.0
    return ux, uy, uz


def _fft_xz(field):
    return torch.fft.fftn(field, dim=(2, 3), norm='ortho')


def _ifft_xz(field_hat):
    return torch.fft.ifftn(field_hat, dim=(2, 3), norm='ortho').real


def _apply_matrix_to_hat(field_hat, M):
    # field_hat: [Ny, Nx, Nz], M: [Nx*Nz, Ny, Ny]
    ny, nx, nz = field_hat.shape
    vec = field_hat.permute(1, 2, 0).reshape(nx * nz, ny)
    out = torch.matmul(M.to(vec.dtype), vec.unsqueeze(-1)).squeeze(-1)
    return out.reshape(nx, nz, ny).permute(2, 0, 1).contiguous()


def _solve_batched_hat(rhs_hat, A):
    # rhs_hat: [Ny, Nx, Nz], A: [Nx*Nz, Ny, Ny]
    ny, nx, nz = rhs_hat.shape
    rhs = rhs_hat.permute(1, 2, 0).reshape(nx * nz, ny).contiguous()
    sol = torch.linalg.solve(A.to(rhs.dtype), rhs.unsqueeze(-1)).squeeze(-1)
    return sol.reshape(nx, nz, ny).permute(2, 0, 1).contiguous()


def _solve_1d(rhs, A):
    # rhs: [Ny] complex, A: [Ny, Ny] real/complex
    return torch.linalg.solve(A.to(rhs.dtype), rhs.unsqueeze(-1)).squeeze(-1)


def _apply_real_matrix_y(M, field_hat):
    # M: [Ny, Ny] real, field_hat: [Ny, Nx, Nz] complex/real
    return torch.einsum('ij,jkl->ikl', M.to(device=field_hat.device, dtype=field_hat.dtype), field_hat)


def _solve_lu_real_system(lu, pivots, rhs):
    rhs_t_real = rhs.real.transpose(0, 1).contiguous()
    sol_t_real = torch.linalg.lu_solve(lu, pivots, rhs_t_real)
    if rhs.is_complex():
        rhs_t_imag = rhs.imag.transpose(0, 1).contiguous()
        sol_t_imag = torch.linalg.lu_solve(lu, pivots, rhs_t_imag)
        sol = torch.complex(sol_t_real, sol_t_imag).transpose(0, 1).contiguous()
    else:
        sol = sol_t_real.transpose(0, 1).contiguous()
    return sol


def _solve_grouped_lu(rhs_hat, mode_groups, lu_stack, pivots_stack):
    ny, nx, nz = rhs_hat.shape
    rhs = rhs_hat.permute(1, 2, 0).reshape(nx * nz, ny).contiguous()
    sol = torch.empty_like(rhs)
    for group_idx, mode_ids in enumerate(mode_groups):
        rhs_group = rhs.index_select(0, mode_ids)
        sol_group = _solve_lu_real_system(lu_stack[group_idx], pivots_stack[group_idx], rhs_group)
        sol.index_copy_(0, mode_ids, sol_group)
    return sol.reshape(nx, nz, ny).permute(2, 0, 1).contiguous()


def _build_mode_groups(k2):
    flat_k2 = k2.reshape(-1)
    unique_k2, inverse = torch.unique(flat_k2, sorted=True, return_inverse=True)
    mode_groups = []
    for idx in range(unique_k2.numel()):
        mode_groups.append(torch.nonzero(inverse == idx, as_tuple=False).squeeze(1))
    return unique_k2, mode_groups


def _factorize_real_matrix(A):
    return torch.linalg.lu_factor(A.contiguous())


def _build_kmm_linear_cache(ny, nx, nz, D1, D2, D4, nu, dt, k2, mode_groups, unique_k2, device, dtype):
    eye = torch.eye(ny, device=device, dtype=dtype)

    # Mean-mode Helmholtz for tangential velocities (Dirichlet at the walls)
    A0 = eye - 0.5 * nu * dt * D2
    A0[0, :] = 0.0
    A0[0, 0] = 1.0
    A0[-1, :] = 0.0
    A0[-1, -1] = 1.0

    # Impose v=0 and dv/dy=0 at both walls.
    D1c = D1.to(device=device, dtype=dtype)
    e0 = torch.zeros(ny, device=device, dtype=dtype)
    e0[0] = 1.0
    eN = torch.zeros(ny, device=device, dtype=dtype)
    eN[-1] = 1.0

    n_groups = unique_k2.numel()
    A_eta = torch.empty(n_groups, ny, ny, device=device, dtype=dtype)
    A_v = torch.empty(n_groups, ny, ny, device=device, dtype=dtype)
    for group_idx in range(n_groups):
        lam = float(unique_k2[group_idx].item())

        A_eta_i = eye - 0.5 * nu * dt * (D2 - lam * eye)
        A_eta_i[0, :] = 0.0
        A_eta_i[0, 0] = 1.0
        A_eta_i[-1, :] = 0.0
        A_eta_i[-1, -1] = 1.0
        A_eta[group_idx] = A_eta_i

        A_v_i = D2 - lam * eye - 0.5 * nu * dt * (D4 - 2.0 * lam * D2 + (lam ** 2) * eye)
        A_v_i[0, :] = e0
        A_v_i[1, :] = D1c[0]
        A_v_i[-2, :] = D1c[-1]
        A_v_i[-1, :] = eN
        A_v[group_idx] = A_v_i

    lu_eta, piv_eta = _factorize_real_matrix(A_eta)
    del A_eta
    lu_v, piv_v = _factorize_real_matrix(A_v)
    del A_v

    lu_A0, piv_A0 = _factorize_real_matrix(A0)

    return dict(
        nu=nu,
        dt=dt,
        D1=D1,
        D2=D2,
        D4=D4,
        k2=k2,
        unique_k2=unique_k2,
        mode_groups=mode_groups,
        lu_eta=lu_eta,
        piv_eta=piv_eta,
        lu_v=lu_v,
        piv_v=piv_v,
        lu_A0=lu_A0,
        piv_A0=piv_A0,
    )


def _reconstruct_from_v_eta(v_hat, eta_hat, D1, kx, kz, zero_mode, ux0_hat, uz0_hat):
    # v_hat, eta_hat: [Ny, Nx, Nz]
    ny, nx, nz = v_hat.shape
    device = v_hat.device
    dtype = v_hat.real.dtype
    dvdy_hat = torch.einsum(
        'ij,jkl->ikl',
        D1.to(device=device, dtype=dtype).to(v_hat.dtype),
        v_hat,
    )

    k2 = kx.view(nx, 1) ** 2 + kz.view(1, nz) ** 2
    inv_k2 = torch.zeros_like(k2)
    inv_k2[k2 > 0] = 1.0 / k2[k2 > 0]

    ux_hat = 1j * (
        kx.view(1, nx, 1) * dvdy_hat - kz.view(1, 1, nz) * eta_hat
    ) * inv_k2.view(1, nx, nz)
    uz_hat = 1j * (
        kz.view(1, 1, nz) * dvdy_hat + kx.view(1, nx, 1) * eta_hat
    ) * inv_k2.view(1, nx, nz)

    # Mean (kx, kz) = (0, 0) mode handled separately, exactly as in KMM spirit.
    ux_hat[:, 0, 0] = ux0_hat
    uz_hat[:, 0, 0] = uz0_hat
    v_hat[:, 0, 0] = 0.0
    eta_hat[:, 0, 0] = 0.0
    return ux_hat, v_hat, uz_hat


def navier_stokes_3d(
    velocity_x,
    velocity_y,
    velocity_z,
    visc,
    T,
    delta_t=1e-4,
    record_steps=1,
    pressure_grad=0.0,
    Lx=2 * math.pi,
    Lz=math.pi,
):
    """
    KMM-inspired 3D incompressible channel-flow data generator.

    Relative to the earlier prototype, this version moves closer to
    `spectralDNS/solvers/KMM.py` in two specific ways:

    1) It evolves *primary* wall-normal variables rather than projecting the
       full velocity after every step:
          - v = uy (wall-normal velocity)
          - eta = omega_y = dz(ux) - dx(uz) (wall-normal vorticity)

    2) It uses a Crank-Nicolson / Adams-Bashforth-2 style time step:
          - AB2 extrapolation for the nonlinear term in vortex form u x omega
          - CN implicit treatment for diffusion
          - a biharmonic wall-normal solve for v
          - a Helmholtz solve for eta
          - separate 1D Helmholtz solves for the mean tangential modes

    The resulting solver is still a compact PyTorch prototype, not a line-by-line
    reimplementation of spectralDNS/KMM, but it is much closer in variable
    choice and time integration structure than the earlier projection-based version.
    """
    if velocity_x.ndim != 4:
        raise ValueError("Expected velocity_x/y/z with shape [B, Ny, Nx, Nz]")

    B, ny, nx, nz = velocity_x.shape
    steps = math.ceil(T / delta_t)
    record_every = max(1, steps // max(1, record_steps))

    device = velocity_x.device
    output_dtype = velocity_x.dtype
    # spectralDNS/KMM runs in double precision; we mirror that internally even
    # if the caller provides float32 tensors. This greatly improves the
    # enforcement of the Chebyshev wall constraints and reduces divergence drift.
    work_dtype = torch.float64 if output_dtype != torch.float64 else output_dtype

    velocity_x = velocity_x.to(work_dtype)
    velocity_y = velocity_y.to(work_dtype)
    velocity_z = velocity_z.to(work_dtype)
    dtype = work_dtype
    visc = torch.as_tensor(visc, device=device, dtype=dtype).reshape(-1)
    if visc.numel() == 1:
        visc = visc.repeat(B)

    _, D1 = _cheb_diff_matrix(ny, device=device, dtype=dtype)
    D2 = D1 @ D1
    D4 = D2 @ D2
    kx = 2.0 * math.pi * torch.fft.fftfreq(nx, d=Lx / nx, device=device, dtype=dtype)
    kz = 2.0 * math.pi * torch.fft.fftfreq(nz, d=Lz / nz, device=device, dtype=dtype)
    k2 = kx.view(nx, 1) ** 2 + kz.view(1, nz) ** 2
    unique_k2, mode_groups = _build_mode_groups(k2)

    # 2/3-rule filter on the two periodic directions (compact and robust).
    mx = (2.0 / 3.0) * (nx // 2)
    mz = (2.0 / 3.0) * (nz // 2)
    ix = torch.fft.fftfreq(nx, d=1.0 / nx, device=device).abs() <= mx
    iz = torch.fft.fftfreq(nz, d=1.0 / nz, device=device).abs() <= mz
    dealias = (ix.view(nx, 1) & iz.view(1, nz)).to(dtype)

    ux = velocity_x.clone()
    uy = velocity_y.clone()
    uz = velocity_z.clone()
    ux, uy, uz = _zero_walls(ux, uy, uz)

    sol_x = torch.zeros(B, ny, nx, nz, record_steps, dtype=output_dtype, device='cpu')
    sol_y = torch.zeros(B, ny, nx, nz, record_steps, dtype=output_dtype, device='cpu')
    sol_z = torch.zeros(B, ny, nx, nz, record_steps, dtype=output_dtype, device='cpu')
    sol_t = torch.zeros(record_steps, dtype=output_dtype)

    c = 0
    t = 0.0

    cx_hat_prev = None
    cy_hat_prev = None
    cz_hat_prev = None

    linear_caches = []
    for b in range(B):
        nu = float(visc[b].item())
        linear_caches.append(
            _build_kmm_linear_cache(
                ny=ny,
                nx=nx,
                nz=nz,
                D1=D1,
                D2=D2,
                D4=D4,
                nu=nu,
                dt=delta_t,
                k2=k2,
                mode_groups=mode_groups,
                unique_k2=unique_k2,
                device=device,
                dtype=dtype,
            )
        )

    for j in range(steps):
        # Nonlinear term in vortex form, matching the default KMM choice.
        wx, wy, wz = _curl(ux, uy, uz, D1, kx, kz)
        cx = uy * wz - uz * wy
        cy = uz * wx - ux * wz
        cz = ux * wy - uy * wx

        if pressure_grad != 0.0:
            cx = cx + float(pressure_grad)

        ux_hat_n = _fft_xz(ux)
        uy_hat_n = _fft_xz(uy)
        uz_hat_n = _fft_xz(uz)

        eta_hat_n = 1j * kz.view(1, 1, 1, nz) * ux_hat_n - 1j * kx.view(1, 1, nx, 1) * uz_hat_n
        v_hat_n = uy_hat_n.clone()

        cx_hat = _fft_xz(cx) * dealias.view(1, 1, nx, nz)
        cy_hat = _fft_xz(cy) * dealias.view(1, 1, nx, nz)
        cz_hat = _fft_xz(cz) * dealias.view(1, 1, nx, nz)

        if cx_hat_prev is None:
            cx_ab = cx_hat
            cy_ab = cy_hat
            cz_ab = cz_hat
        else:
            cx_ab = 1.5 * cx_hat - 0.5 * cx_hat_prev
            cy_ab = 1.5 * cy_hat - 0.5 * cy_hat_prev
            cz_ab = 1.5 * cz_hat - 0.5 * cz_hat_prev

        cx_hat_prev = cx_hat.clone()
        cy_hat_prev = cy_hat.clone()
        cz_hat_prev = cz_hat.clone()

        ux_hat_np1 = torch.zeros_like(ux_hat_n)
        uy_hat_np1 = torch.zeros_like(uy_hat_n)
        uz_hat_np1 = torch.zeros_like(uz_hat_n)

        for b in range(B):
            cache = linear_caches[b]
            nu = cache['nu']

            # KMM-like forcing terms for the primary variables.
            s_hat = 1j * kx.view(1, nx, 1) * cx_ab[b] + 1j * kz.view(1, 1, nz) * cz_ab[b]
            f_v = -k2.view(1, nx, nz) * cy_ab[b]
            f_v = f_v - torch.einsum(
                'ij,jkl->ikl',
                D1.to(device=device, dtype=dtype).to(s_hat.dtype),
                s_hat,
            )
            f_eta = 1j * kz.view(1, 1, nz) * cx_ab[b] - 1j * kx.view(1, nx, 1) * cz_ab[b]

            # Advance eta with CN Helmholtz, eta|walls = 0.
            D2_eta = _apply_real_matrix_y(D2, eta_hat_n[b])
            rhs_eta = eta_hat_n[b] + 0.5 * nu * delta_t * (D2_eta - k2.view(1, nx, nz) * eta_hat_n[b])
            rhs_eta = rhs_eta + delta_t * f_eta
            rhs_eta[0, ...] = 0.0
            rhs_eta[-1, ...] = 0.0
            eta_hat_np1 = _solve_grouped_lu(rhs_eta, cache['mode_groups'], cache['lu_eta'], cache['piv_eta'])
            eta_hat_np1[:, 0, 0] = 0.0

            # Advance wall-normal velocity with CN biharmonic,
            # v=0 and dv/dy=0 at both walls.
            D2_v = _apply_real_matrix_y(D2, v_hat_n[b])
            D4_v = _apply_real_matrix_y(D4, v_hat_n[b])
            rhs_v = D2_v - k2.view(1, nx, nz) * v_hat_n[b]
            rhs_v = rhs_v + 0.5 * nu * delta_t * (
                D4_v
                - 2.0 * k2.view(1, nx, nz) * D2_v
                + (k2 ** 2).view(1, nx, nz) * v_hat_n[b]
            )
            rhs_v = rhs_v + delta_t * f_v
            rhs_v[0, ...] = 0.0
            rhs_v[1, ...] = 0.0
            rhs_v[-2, ...] = 0.0
            rhs_v[-1, ...] = 0.0
            v_hat_np1 = _solve_grouped_lu(rhs_v, cache['mode_groups'], cache['lu_v'], cache['piv_v'])
            v_hat_np1[:, 0, 0] = 0.0

            # Mean-mode tangential velocities, solved separately as in KMM.
            ux0_n = ux_hat_n[b, :, 0, 0]
            uz0_n = uz_hat_n[b, :, 0, 0]
            cx0_ab = cx_ab[b, :, 0, 0]
            cz0_ab = cz_ab[b, :, 0, 0]

            rhs_ux0 = ux0_n + 0.5 * nu * delta_t * (D2.to(device=device, dtype=ux0_n.dtype) @ ux0_n) + delta_t * cx0_ab
            rhs_uz0 = uz0_n + 0.5 * nu * delta_t * (D2.to(device=device, dtype=uz0_n.dtype) @ uz0_n) + delta_t * cz0_ab
            rhs_ux0[0] = 0.0
            rhs_ux0[-1] = 0.0
            rhs_uz0[0] = 0.0
            rhs_uz0[-1] = 0.0
            ux0_np1 = _solve_lu_real_system(cache['lu_A0'], cache['piv_A0'], rhs_ux0.unsqueeze(0)).squeeze(0)
            uz0_np1 = _solve_lu_real_system(cache['lu_A0'], cache['piv_A0'], rhs_uz0.unsqueeze(0)).squeeze(0)
            ux0_np1[0] = 0.0
            ux0_np1[-1] = 0.0
            uz0_np1[0] = 0.0
            uz0_np1[-1] = 0.0

            ux_hat_b, uy_hat_b, uz_hat_b = _reconstruct_from_v_eta(
                v_hat=v_hat_np1,
                eta_hat=eta_hat_np1,
                D1=D1,
                kx=kx,
                kz=kz,
                zero_mode=None,
                ux0_hat=ux0_np1,
                uz0_hat=uz0_np1,
            )
            ux_hat_np1[b] = ux_hat_b
            uy_hat_np1[b] = uy_hat_b
            uz_hat_np1[b] = uz_hat_b

        ux = _ifft_xz(ux_hat_np1)
        uy = _ifft_xz(uy_hat_np1)
        uz = _ifft_xz(uz_hat_np1)
        ux, uy, uz = _zero_walls(ux, uy, uz)

        t += delta_t
        if ((j + 1) % record_every == 0) and (c < record_steps):
            sol_x[..., c] = ux.detach().to(dtype=output_dtype).cpu()
            sol_y[..., c] = uy.detach().to(dtype=output_dtype).cpu()
            sol_z[..., c] = uz.detach().to(dtype=output_dtype).cpu()
            sol_t[c] = torch.tensor(t, dtype=output_dtype)
            c += 1
            print(float(t), float(ux.abs().max()), float(uy.abs().max()), float(uz.abs().max()))

    return sol_x[..., :c], sol_y[..., :c], sol_z[..., :c], sol_t[:c]
