from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn


TensorLike = Union[torch.Tensor, Sequence[torch.Tensor]]


class ChannelKMMPhysicsLoss(nn.Module):
    """
    Channel-flow physics loss with the same effective weighting convention
    used in the searched v2/v3 teacher code.

    Expected trajectory shape:
        [B, T, 3, Ny, Nx, Nz]
    """

    def __init__(
        self,
        Ny: int,
        Nx: int,
        Nz: int,
        *,
        Lx: float,
        Lz: float,
        dt: float,
        default_nu: float = 1.0 / 200.0,
        default_pressure_grad: float = 0.0,
        dealias: bool = True,
        fft_norm: str = "forward",
        weights: Optional[Dict[str, float]] = None,
        eps: float = 1e-14,
    ) -> None:
        super().__init__()
        if Ny < 5:
            raise ValueError("Ny must be >= 5 so the v-equation has interior rows.")
        if Nx < 2 or Nz < 2:
            raise ValueError("Nx and Nz must be >= 2.")
        if fft_norm not in {"backward", "forward", "ortho"}:
            raise ValueError("fft_norm must be one of {'backward', 'forward', 'ortho'}.")

        self.Ny = int(Ny)
        self.Nx = int(Nx)
        self.Nz = int(Nz)
        self.Lx = float(Lx)
        self.Lz = float(Lz)
        self.dt = float(dt)
        self.default_nu = float(default_nu)
        self.default_pressure_grad = float(default_pressure_grad)
        self.dealias = bool(dealias)
        self.fft_norm = fft_norm
        self.eps = float(eps)

        y, Dy = self._cheb_lobatto_diff_matrix(Ny)
        Dyy = Dy @ Dy

        kx = 2.0 * torch.pi * torch.fft.fftfreq(Nx, d=Lx / Nx, dtype=torch.float32)
        kz = 2.0 * torch.pi * torch.fft.fftfreq(Nz, d=Lz / Nz, dtype=torch.float32)
        kxg = kx.view(1, 1, 1, Nx, 1)
        kzg = kz.view(1, 1, 1, 1, Nz)
        k2 = kxg.square() + kzg.square()
        nonzero_mode = k2 > 0.0

        if dealias:
            kx_cut = (2.0 / 3.0) * kx.abs().max()
            kz_cut = (2.0 / 3.0) * kz.abs().max()
            dealias_mask = (
                (kx.abs() <= kx_cut).view(1, 1, 1, Nx, 1)
                & (kz.abs() <= kz_cut).view(1, 1, 1, 1, Nz)
            )
        else:
            dealias_mask = torch.ones((1, 1, 1, Nx, Nz), dtype=torch.bool)

        default_weights = {
            "eta": 1.0,
            "v": 1.0,
            "zero": 1.0,
            "recon": 0.25,
            "div": 0.25,
            "bc": 1.0,
            "mean_mode": 0.25,
        }
        if weights is not None:
            default_weights.update(weights)
        self.weights = default_weights

        self.register_buffer("y", y, persistent=False)
        self.register_buffer("Dy", Dy, persistent=False)
        self.register_buffer("Dyy", Dyy, persistent=False)
        self.register_buffer("kx", kxg, persistent=False)
        self.register_buffer("kz", kzg, persistent=False)
        self.register_buffer("k2", k2, persistent=False)
        self.register_buffer("nonzero_mode", nonzero_mode, persistent=False)
        self.register_buffer("dealias_mask", dealias_mask, persistent=False)

    @staticmethod
    def _cheb_lobatto_diff_matrix(Ny: int) -> tuple[torch.Tensor, torch.Tensor]:
        N = Ny - 1
        j = torch.arange(Ny, dtype=torch.float32)
        y = torch.cos(torch.pi * j / N)
        c = torch.ones(Ny, dtype=torch.float32)
        c[0] = 2.0
        c[-1] = 2.0
        c = c * ((-1.0) ** j)

        Y = y[:, None]
        dY = Y - Y.T
        D = (c[:, None] / c[None, :]) / (dY + torch.eye(Ny, dtype=torch.float32))
        D = D - torch.diag(torch.diag(D))
        D = D + torch.diag(-D.sum(dim=1))
        return y, D

    def _as_trajectory(self, u: TensorLike) -> torch.Tensor:
        if isinstance(u, (list, tuple)):
            u = torch.stack(list(u), dim=1)
        if not isinstance(u, torch.Tensor):
            raise TypeError("u must be a Tensor or a list/tuple of Tensors.")
        if u.ndim != 6:
            raise ValueError("u must have shape [B, T, 3, Ny, Nx, Nz].")
        if u.shape[2] != 3:
            raise ValueError("u.shape[2] must be 3, corresponding to (ux, uy, uz).")
        if u.shape[3:] != (self.Ny, self.Nx, self.Nz):
            raise ValueError(f"Expected spatial shape {(self.Ny, self.Nx, self.Nz)}, got {tuple(u.shape[3:])}.")
        if u.shape[1] < 2:
            raise ValueError("Need at least two states [u^n, u^{n+1}] to form a one-step residual.")
        return u

    def _extract_param(self, u: torch.Tensor, param: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        batch = u.shape[0]
        if param is None:
            nu = torch.full((batch, 1, 1, 1, 1), self.default_nu, device=u.device, dtype=u.dtype)
            pressure_grad = torch.full((batch, 1, 1, 1, 1), self.default_pressure_grad, device=u.device, dtype=u.dtype)
            return nu, pressure_grad

        if param.ndim == 1:
            param = param.unsqueeze(0)
        if param.shape[0] != batch:
            raise ValueError(f"param batch size {param.shape[0]} does not match trajectory batch size {batch}.")
        param = param.to(device=u.device, dtype=u.dtype)
        nu = param[:, 0].reshape(batch, 1, 1, 1, 1)
        if param.shape[-1] >= 3:
            pressure_grad = param[:, 2].reshape(batch, 1, 1, 1, 1)
        else:
            pressure_grad = torch.full_like(nu, self.default_pressure_grad)
        return nu, pressure_grad

    def _fft2(self, x: torch.Tensor) -> torch.Tensor:
        return torch.fft.fftn(x, dim=(-2, -1), norm=self.fft_norm)

    def _ifft2(self, x_hat: torch.Tensor) -> torch.Tensor:
        return torch.fft.ifftn(x_hat, dim=(-2, -1), norm=self.fft_norm)

    def _apply_y_matrix(self, M: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        M = M.to(dtype=f.dtype, device=f.device)
        return torch.einsum("ij,...jmn->...imn", M, f)

    def _apply_y_matrix_1d(self, M: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        M = M.to(dtype=f.dtype, device=f.device)
        return torch.einsum("ij,...j->...i", M, f)

    def _dy(self, f: torch.Tensor) -> torch.Tensor:
        return self._apply_y_matrix(self.Dy, f)

    def _apply_L(self, f_hat: torch.Tensor) -> torch.Tensor:
        return self._apply_y_matrix(self.Dyy, f_hat) - self.k2.to(f_hat.device) * f_hat

    @staticmethod
    def _mean_square(x: torch.Tensor) -> torch.Tensor:
        if x.is_complex():
            return (x.real.square() + x.imag.square()).mean()
        return x.square().mean()

    def _sanitize(self, x: torch.Tensor, cap: float = 1.0e6) -> torch.Tensor:
        return torch.nan_to_num(x, nan=0.0, posinf=cap, neginf=-cap)

    def _curl_and_div(self, ux: torch.Tensor, uy: torch.Tensor, uz: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ux_hat = self._fft2(ux)
        uy_hat = self._fft2(uy)
        uz_hat = self._fft2(uz)

        dx_ux = self._ifft2(1j * self.kx.to(ux_hat.device) * ux_hat).real
        dx_uy = self._ifft2(1j * self.kx.to(uy_hat.device) * uy_hat).real
        dx_uz = self._ifft2(1j * self.kx.to(uz_hat.device) * uz_hat).real

        dz_ux = self._ifft2(1j * self.kz.to(ux_hat.device) * ux_hat).real
        dz_uy = self._ifft2(1j * self.kz.to(uy_hat.device) * uy_hat).real
        dz_uz = self._ifft2(1j * self.kz.to(uz_hat.device) * uz_hat).real

        dy_ux = self._dy(ux)
        dy_uy = self._dy(uy)
        dy_uz = self._dy(uz)

        wx = dy_uz - dz_uy
        wy = dz_ux - dx_uz
        wz = dx_uy - dy_ux
        div = dx_ux + dy_uy + dz_uz
        return wx, wy, wz, div, dy_uy

    def _nonlinear_hat(
        self,
        ux: torch.Tensor,
        uy: torch.Tensor,
        uz: torch.Tensor,
        pressure_grad: torch.Tensor,
    ) -> torch.Tensor:
        wx, wy, wz, _, _ = self._curl_and_div(ux, uy, uz)
        cx = uy * wz - uz * wy + pressure_grad
        cy = uz * wx - ux * wz
        cz = ux * wy - uy * wx
        c_hat = self._fft2(torch.stack((cx, cy, cz), dim=2))
        if self.dealias:
            c_hat = c_hat * self.dealias_mask.to(device=c_hat.device)
        return c_hat

    @staticmethod
    def _ab2(c_hat_curr: torch.Tensor) -> torch.Tensor:
        c_ab = c_hat_curr.clone()
        if c_hat_curr.shape[1] > 1:
            c_ab[:, 1:] = 1.5 * c_hat_curr[:, 1:] - 0.5 * c_hat_curr[:, :-1]
        return c_ab

    def _reconstruct_ux_uz_hat(
        self,
        v_hat: torch.Tensor,
        eta_hat: torch.Tensor,
        ux0_hat: torch.Tensor,
        uz0_hat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dy_v_hat = self._apply_y_matrix(self.Dy, v_hat)
        inv_k2 = torch.where(
            self.nonzero_mode.to(v_hat.device),
            1.0 / self.k2.to(v_hat.device),
            torch.zeros_like(self.k2, device=v_hat.device),
        ).to(dtype=v_hat.real.dtype)
        inv_k2 = inv_k2.to(v_hat.dtype)

        ux_hat = 1j * inv_k2 * (self.kx.to(v_hat.device) * dy_v_hat - self.kz.to(v_hat.device) * eta_hat)
        uz_hat = 1j * inv_k2 * (self.kz.to(v_hat.device) * dy_v_hat + self.kx.to(v_hat.device) * eta_hat)

        ux_hat = ux_hat.clone()
        uz_hat = uz_hat.clone()
        ux_hat[..., 0, 0] = ux0_hat
        uz_hat[..., 0, 0] = uz0_hat
        return ux_hat, uz_hat

    def forward(self, u: TensorLike, param: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        u = self._as_trajectory(u).to(dtype=torch.float32)
        nu, pressure_grad = self._extract_param(u, param)

        ux = u[:, :, 0]
        uy = u[:, :, 1]
        uz = u[:, :, 2]
        dt = self.dt

        ux_hat = self._fft2(ux)
        uy_hat = self._fft2(uy)
        uz_hat = self._fft2(uz)

        v_hat = uy_hat
        eta_hat = 1j * self.kz.to(ux_hat.device) * ux_hat - 1j * self.kx.to(ux_hat.device) * uz_hat
        eta = self._ifft2(eta_hat).real

        c_hat_all = self._nonlinear_hat(ux, uy, uz, pressure_grad)
        c_hat_curr = c_hat_all[:, :-1]
        c_ab_hat = self._ab2(c_hat_curr)

        cx_ab_hat = c_ab_hat[:, :, 0]
        cy_ab_hat = c_ab_hat[:, :, 1]
        cz_ab_hat = c_ab_hat[:, :, 2]

        eta_n = eta_hat[:, :-1]
        eta_np1 = eta_hat[:, 1:]
        Leta_n = self._apply_L(eta_n)
        Leta_np1 = self._apply_L(eta_np1)
        f_eta_hat = 1j * self.kz.to(eta_n.device) * cx_ab_hat - 1j * self.kx.to(eta_n.device) * cz_ab_hat

        R_eta_hat = (eta_np1 - 0.5 * nu * dt * Leta_np1) - (eta_n + 0.5 * nu * dt * Leta_n) - dt * f_eta_hat
        R_eta_hat = R_eta_hat * self.nonzero_mode.to(R_eta_hat.device)
        R_eta = self._ifft2(R_eta_hat[:, :, 1:-1]).real
        loss_eta = self._mean_square(R_eta)

        v_n = v_hat[:, :-1]
        v_np1 = v_hat[:, 1:]
        Lv_n = self._apply_L(v_n)
        Lv_np1 = self._apply_L(v_np1)
        L2v_n = self._apply_L(Lv_n)
        L2v_np1 = self._apply_L(Lv_np1)
        div_c_hat = 1j * self.kx.to(v_n.device) * cx_ab_hat + 1j * self.kz.to(v_n.device) * cz_ab_hat
        f_v_hat = -self.k2.to(v_n.device) * cy_ab_hat - self._apply_y_matrix(self.Dy, div_c_hat)

        R_v_hat = (Lv_np1 - 0.5 * nu * dt * L2v_np1) - (Lv_n + 0.5 * nu * dt * L2v_n) - dt * f_v_hat
        R_v_hat = R_v_hat * self.nonzero_mode.to(R_v_hat.device)
        R_v = self._ifft2(R_v_hat[:, :, 2:-2]).real
        loss_v = self._mean_square(R_v)

        ux0_n = ux_hat[:, :-1, :, 0, 0]
        ux0_np1 = ux_hat[:, 1:, :, 0, 0]
        uz0_n = uz_hat[:, :-1, :, 0, 0]
        uz0_np1 = uz_hat[:, 1:, :, 0, 0]
        cx0_ab = cx_ab_hat[..., 0, 0]
        cz0_ab = cz_ab_hat[..., 0, 0]

        Dyy_ux0_n = self._apply_y_matrix_1d(self.Dyy, ux0_n)
        Dyy_ux0_np1 = self._apply_y_matrix_1d(self.Dyy, ux0_np1)
        Dyy_uz0_n = self._apply_y_matrix_1d(self.Dyy, uz0_n)
        Dyy_uz0_np1 = self._apply_y_matrix_1d(self.Dyy, uz0_np1)

        # Zero-mode fields live on [B, T-1, Ny], so diffusion uses a reduced
        # viscosity view instead of the full [B,1,1,1,1] broadcast shape.
        nu_zero = nu.view(u.shape[0], 1, 1)
        R_ux0 = (ux0_np1 - 0.5 * nu_zero * dt * Dyy_ux0_np1) - (ux0_n + 0.5 * nu_zero * dt * Dyy_ux0_n) - dt * cx0_ab
        R_uz0 = (uz0_np1 - 0.5 * nu_zero * dt * Dyy_uz0_np1) - (uz0_n + 0.5 * nu_zero * dt * Dyy_uz0_n) - dt * cz0_ab
        loss_zero = self._mean_square(R_ux0[..., 1:-1]) + self._mean_square(R_uz0[..., 1:-1])

        ux_rec_hat, uz_rec_hat = self._reconstruct_ux_uz_hat(v_hat, eta_hat, ux_hat[..., 0, 0], uz_hat[..., 0, 0])
        ux_rec = self._ifft2(ux_rec_hat).real
        uz_rec = self._ifft2(uz_rec_hat).real
        loss_recon = self._mean_square(ux_rec - ux) + self._mean_square(uz_rec - uz)

        _, _, _, div, dy_v = self._curl_and_div(ux, uy, uz)
        loss_div = self._mean_square(div)

        loss_wall_vel = (
            self._mean_square(ux[:, :, 0]) + self._mean_square(ux[:, :, -1])
            + self._mean_square(uy[:, :, 0]) + self._mean_square(uy[:, :, -1])
            + self._mean_square(uz[:, :, 0]) + self._mean_square(uz[:, :, -1])
        )
        loss_wall_dyv = self._mean_square(dy_v[:, :, 0]) + self._mean_square(dy_v[:, :, -1])
        loss_wall_eta = self._mean_square(eta[:, :, 0]) + self._mean_square(eta[:, :, -1])
        loss_bc = loss_wall_vel + loss_wall_dyv + loss_wall_eta

        loss_mean_mode = self._mean_square(v_hat[..., 0, 0]) + self._mean_square(eta_hat[..., 0, 0])

        total = (
            self.weights["eta"] * loss_eta * 1000
            + self.weights["v"] * loss_v
            + self.weights["zero"] * loss_zero * 1000
            + self.weights["recon"] * loss_recon
            + self.weights["div"] * loss_div
            + self.weights["bc"] * loss_bc
            + self.weights["mean_mode"] * loss_mean_mode
        )

        return {
            "loss": total,
            "eta": loss_eta,
            "v": loss_v,
            "zero": loss_zero,
            "recon": loss_recon,
            "div": loss_div,
            "bc": loss_bc,
            "mean_mode": loss_mean_mode,
            "wall_vel": loss_wall_vel,
            "wall_dyv": loss_wall_dyv,
            "wall_eta": loss_wall_eta,
        }


def to_kmm_trajectory(trajectory: torch.Tensor) -> torch.Tensor:
    # [B, Ny, Nx, Nz, 3, T] -> [B, T, 3, Ny, Nx, Nz]
    return trajectory.permute(0, 5, 4, 1, 2, 3).contiguous()
