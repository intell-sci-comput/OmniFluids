from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        factor: int = 4,
        n_layers: int = 2,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")

        layers: list[nn.Module] = []
        for i in range(n_layers):
            in_dim = dim if i == 0 else dim * factor
            out_dim = dim if i == n_layers - 1 else dim * factor
            layers.append(nn.Linear(in_dim, out_dim))
            if i < n_layers - 1:
                layers.append(nn.GELU())
            elif layer_norm:
                layers.append(nn.LayerNorm(out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _triple(value: int | Iterable[int]) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    values = tuple(int(v) for v in value)
    if len(values) != 3:
        raise ValueError("kernel_size must be an int or an iterable of length 3")
    return values


class XZPeriodicConv3d(nn.Module):
    """3D convolution for tensors with layout [B, Ny, Nx, Nz, C].

    x and z are periodic; y is wall-normal and non-periodic.
    Internally Conv3d uses [B, C, Ny, Nx, Nz].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Iterable[int] = 3,
        bias: bool = True,
        y_padding_mode: str = "replicate",
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        ky, kx, kz = _triple(kernel_size)
        for name, k in [("ky", ky), ("kx", kx), ("kz", kz)]:
            if k < 1 or k % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer, got {k}")
        if y_padding_mode not in {"replicate", "reflect", "constant"}:
            raise ValueError("y_padding_mode must be 'replicate', 'reflect', or 'constant'")

        self.pad_y = ky // 2
        self.pad_x = kx // 2
        self.pad_z = kz // 2
        self.y_padding_mode = y_padding_mode
        self.conv = nn.Conv3d(
            int(in_channels),
            int(out_channels),
            kernel_size=(ky, kx, kz),
            padding=0,
            bias=bias,
        )
        if zero_init:
            nn.init.zeros_(self.conv.weight)
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, Ny, Nx, Nz]
        if self.pad_x > 0 or self.pad_z > 0:
            x = F.pad(x, (self.pad_z, self.pad_z, self.pad_x, self.pad_x, 0, 0), mode="circular")
        if self.pad_y > 0:
            if self.y_padding_mode == "constant":
                x = F.pad(x, (0, 0, 0, 0, self.pad_y, self.pad_y), mode="constant", value=0.0)
            else:
                x = F.pad(x, (0, 0, 0, 0, self.pad_y, self.pad_y), mode=self.y_padding_mode)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, Ny, Nx, Nz, C]
        out_dtype = x.dtype
        h = x.float().permute(0, 4, 1, 2, 3).contiguous()
        h = self._pad(h)
        h = self.conv(h)
        h = h.permute(0, 2, 3, 4, 1).contiguous()
        return h.to(dtype=out_dtype)


class LocalConvBlock(nn.Module):
    """Residual local 3D convolution branch for hidden features."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        kernel_size: int | Iterable[int] = 3,
        y_padding_mode: str = "replicate",
        zero_init: bool = True,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim or dim)
        self.norm = nn.LayerNorm(dim)
        self.conv1 = XZPeriodicConv3d(dim, hidden_dim, kernel_size, y_padding_mode=y_padding_mode)
        self.act = nn.GELU()
        self.conv2 = XZPeriodicConv3d(hidden_dim, dim, kernel_size, y_padding_mode=y_padding_mode, zero_init=zero_init)
        self.residual_scale = float(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.conv1(h)
        h = self.act(h)
        h = self.conv2(h)
        return self.residual_scale * h


class DeltaRefiner(nn.Module):
    """Optional local conv refiner for decoded velocity increments.

    Input/output layout: [B, Ny, Nx, Nz, 3, T].
    """

    def __init__(
        self,
        channels: int = 3,
        hidden_dim: int = 32,
        kernel_size: int | Iterable[int] = 3,
        y_padding_mode: str = "replicate",
        zero_init: bool = True,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv1 = XZPeriodicConv3d(channels, hidden_dim, kernel_size, y_padding_mode=y_padding_mode)
        self.act = nn.GELU()
        self.conv2 = XZPeriodicConv3d(hidden_dim, channels, kernel_size, y_padding_mode=y_padding_mode, zero_init=zero_init)
        self.residual_scale = float(residual_scale)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        if delta.ndim != 6:
            raise ValueError(f"delta must have shape [B, Ny, Nx, Nz, C, T], got {tuple(delta.shape)}")
        b, ny, nx, nz, c, t = delta.shape
        h = delta.permute(0, 5, 1, 2, 3, 4).reshape(b * t, ny, nx, nz, c)
        corr = self.norm(h)
        corr = self.conv1(corr)
        corr = self.act(corr)
        corr = self.conv2(corr)
        h = h + self.residual_scale * corr
        return h.reshape(b, t, ny, nx, nz, c).permute(0, 2, 3, 4, 5, 1).contiguous()


class SpectralConvXZ(nn.Module):
    """Fourier mixing in periodic x-z directions. Layout: [B, Ny, Nx, Nz, C]."""

    def __init__(self, in_channels: int, out_channels: int, modes_x: int, modes_z: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes_x = int(modes_x)
        self.modes_z = int(modes_z)
        scale = 1.0 / max(1, in_channels * out_channels)
        self.weight_pos = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_x, modes_z, 2))
        self.weight_neg = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_x, modes_z, 2))

    @staticmethod
    def compl_mul2d(x_ft: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixz,ioxz->boxz", x_ft, torch.view_as_complex(weight.contiguous()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        b, ny, nx, nz, c = x.shape
        h = x.float().permute(0, 1, 4, 2, 3).reshape(b * ny, c, nx, nz)
        h_ft = torch.fft.rfftn(h, dim=(-2, -1), norm="ortho")
        out_ft = h_ft.new_zeros(b * ny, self.out_channels, nx, nz // 2 + 1)
        mx = min(self.modes_x, nx)
        mz = min(self.modes_z, nz // 2 + 1)
        if mx > 0 and mz > 0:
            out_ft[:, :, :mx, :mz] = self.compl_mul2d(h_ft[:, :, :mx, :mz], self.weight_pos[:, :, :mx, :mz])
            out_ft[:, :, -mx:, :mz] = self.compl_mul2d(h_ft[:, :, -mx:, :mz], self.weight_neg[:, :, :mx, :mz])
        out = torch.fft.irfftn(out_ft, s=(nx, nz), dim=(-2, -1), norm="ortho")
        out = out.reshape(b, ny, self.out_channels, nx, nz).permute(0, 1, 3, 4, 2)
        return out.to(dtype=out_dtype)


class SpectralConvYCheb(nn.Module):
    """Chebyshev spectral mixing in wall-normal y direction.

    Assumes Chebyshev-Lobatto points y_j = cos(pi*j/(Ny-1)).
    Layout: [B, Ny, Nx, Nz, C].
    """

    def __init__(self, in_channels: int, out_channels: int, ny: int, modes_y: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.ny = int(ny)
        self.modes_y = max(1, min(int(modes_y), int(ny)))
        scale = 1.0 / max(1, in_channels * out_channels)
        self.weight = nn.Parameter(scale * torch.randn(in_channels, out_channels, self.modes_y))
        basis, analysis = self._build_cheb_mats(self.ny, self.modes_y)
        self.register_buffer("basis", basis, persistent=False)
        self.register_buffer("analysis", analysis, persistent=False)

    @staticmethod
    def _build_cheb_mats(ny: int, modes_y: int) -> tuple[torch.Tensor, torch.Tensor]:
        k = torch.arange(ny, dtype=torch.float32)
        y = torch.cos(math.pi * k / max(1, ny - 1)).clamp(-1.0, 1.0)
        theta = torch.arccos(y)
        basis = torch.stack([torch.cos(float(m) * theta) for m in range(modes_y)], dim=0)
        synthesis = basis.t().contiguous()
        analysis = torch.linalg.pinv(synthesis).to(torch.float32)
        return basis.contiguous(), analysis.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        b, ny, nx, nz, c = x.shape
        if ny != self.ny:
            raise ValueError(f"Expected Ny={self.ny}, got Ny={ny}")
        h = x.float().permute(0, 2, 3, 4, 1).reshape(b * nx * nz, c, ny)
        analysis = self.analysis.to(device=h.device, dtype=h.dtype)
        basis = self.basis.to(device=h.device, dtype=h.dtype)
        weight = self.weight.to(dtype=h.dtype)
        coeff = torch.einsum("my,bcy->bcm", analysis, h)
        out_coeff = torch.einsum("bcm,com->bom", coeff, weight)
        out = torch.einsum("bom,my->boy", out_coeff, basis)
        out = out.reshape(b, nx, nz, self.out_channels, ny).permute(0, 4, 1, 2, 3)
        return out.to(dtype=out_dtype)


class ChannelFlowBlock(nn.Module):
    def __init__(
        self,
        width: int,
        modes_x: int,
        modes_y: int,
        modes_z: int,
        ny: int,
        param_dim: int,
        factor: int = 4,
        n_ff_layers: int = 2,
        zero_init_conditioning: bool = True,
        use_block_conv: bool = False,
        conv_hidden_factor: float = 1.0,
        conv_kernel_size: int | Iterable[int] = 3,
        conv_y_padding_mode: str = "replicate",
        zero_init_conv: bool = True,
        conv_residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.spectral_xz = SpectralConvXZ(width, width, modes_x, modes_z)
        self.spectral_y = SpectralConvYCheb(width, width, ny=ny, modes_y=modes_y)
        self.local = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.ff = FeedForward(width, factor=factor, n_layers=n_ff_layers, layer_norm=False)
        self.use_block_conv = bool(use_block_conv)
        if self.use_block_conv:
            hidden_dim = max(1, int(round(width * float(conv_hidden_factor))))
            self.local_conv = LocalConvBlock(
                width,
                hidden_dim=hidden_dim,
                kernel_size=conv_kernel_size,
                y_padding_mode=conv_y_padding_mode,
                zero_init=zero_init_conv,
                residual_scale=conv_residual_scale,
            )
        else:
            self.local_conv = nn.Identity()
        self.cond = nn.Sequential(nn.Linear(param_dim, 2 * width), nn.GELU(), nn.Linear(2 * width, 2 * width))
        if zero_init_conditioning:
            nn.init.zeros_(self.cond[-1].weight)
            nn.init.zeros_(self.cond[-1].bias)

    def forward(self, x: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.cond(param).chunk(2, dim=-1)
        gamma = gamma.view(param.shape[0], 1, 1, 1, -1)
        beta = beta.view(param.shape[0], 1, 1, 1, -1)
        mixed = self.spectral_xz(x) + self.spectral_y(x) + self.local(x)
        if self.use_block_conv:
            mixed = mixed + self.local_conv(x)
        mixed = mixed * (1.0 + gamma) + beta
        x = x + mixed
        x = x + self.ff(self.norm(x))
        return x


class TemporalDecoder(nn.Module):
    def __init__(self, width: int, output_steps: int, out_channels: int = 3) -> None:
        super().__init__()
        self.width = int(width)
        self.output_steps = int(output_steps)
        self.out_channels = int(out_channels)
        self.time_embed = nn.Parameter(0.02 * torch.randn(output_steps, width))
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for step in range(self.output_steps):
            h = x + self.time_embed[step].view(1, 1, 1, 1, self.width)
            outputs.append(self.mlp(h))
        return torch.stack(outputs, dim=-1).contiguous()


class ChannelFFNOTeacher(nn.Module):
    """Channel-flow FNO-style teacher with multiple boundary lift families.

    Supported time_parameterization values:
    - old_ramp_tanh: tanh + linear time ramp, no spatial lift.
    - cumsum_tanh: cumulative small increments, no spatial lift.
    - legacy_lift_tanh: old (1-y^2)^2 lift for all components.
    - linear_lift_tanh: (1-y^2) lift for all components. Diagnostic only; m' != 0 at wall.
    - absquadratic_lift_tanh: (1-|y|)^2 lift for all components. Diagnostic only; not recommended.
    - rational_lift_tanh: ((1-y^2)^2) / (((1-y^2)^2) + eps), target value controlled by lift_target_y1.
    - exponential_lift_tanh: 1 - exp(-((1-y^2)^2)/eps), target controlled by lift_target_y1.
    - component_rational_lift_tanh: rational lift with separate tangent/normal y1 targets.
    - component_exponential_lift_tanh: exponential lift with separate tangent/normal y1 targets.
    - component_lift_blend_tanh: u,w blend from legacy to linear; v keeps legacy.
    - projected_ramp_tanh: project tanh increment to satisfy q=0 and D_y q=0 at both walls.
    - projected_cumsum_tanh: cumulative version of projected_ramp_tanh.
    - legacy_plus_projected_tanh: legacy branch plus a scaled projected free branch.

    Input layout: u0 [B, Ny, Nx, Nz, 3], param [B, param_dim].
    Output inference=False: [B, Ny, Nx, Nz, 3, output_steps].
    Output inference=True: [B, Ny, Nx, Nz, 3].
    """

    def __init__(
        self,
        ny: int,
        nx: int,
        nz: int,
        param_dim: int = 3,
        modes_x: int = 16,
        modes_y: int = 16,
        modes_z: int = 12,
        width: int = 32,
        output_steps: int = 40,
        n_layers: int = 6,
        factor: int = 4,
        n_ff_layers: int = 2,
        update_scale: float = 0.25,
        Lx: float = 2 * math.pi,
        Lz: float = math.pi,
        wall_value: float | Sequence[float] | torch.Tensor | None = 0.0,
        enforce_wall: bool = True,
        use_v_bc_projector: bool = False,
        time_parameterization: str = "legacy_lift_tanh",
        lift_target_y1: float = 1.0e-4,
        lift_target_y1_tangent: float = 1.0e-3,
        lift_target_y1_normal: float = 1.0e-4,
        lift_blend_lambda: float = 0.10,
        projected_residual_scale: float = 0.05,
        legacy_branch_scale: float = 1.0,
        free_branch_scale: float = 1.0,
        use_projected_residual_branch: bool | None = None,
        zero_init_conditioning: bool = True,
        use_stem_conv: bool = False,
        use_block_conv: bool = False,
        use_tail_conv: bool = False,
        use_delta_refiner: bool = False,
        conv_hidden_factor: float = 1.0,
        conv_kernel_size: int | Iterable[int] = 3,
        conv_y_padding_mode: str = "replicate",
        zero_init_conv: bool = True,
        conv_residual_scale: float = 1.0,
        delta_refiner_hidden: int | None = None,
    ) -> None:
        super().__init__()
        self.ny = int(ny)
        self.nx = int(nx)
        self.nz = int(nz)
        self.param_dim = int(param_dim)
        self.width = int(width)
        self.output_steps = int(output_steps)
        self.n_layers = int(n_layers)
        self.update_scale = float(update_scale)
        self.Lx = float(Lx)
        self.Lz = float(Lz)
        self.enforce_wall = bool(enforce_wall)
        self.use_v_bc_projector = bool(use_v_bc_projector)
        self.time_parameterization = str(time_parameterization)
        self.lift_target_y1 = float(lift_target_y1)
        self.lift_target_y1_tangent = float(lift_target_y1_tangent)
        self.lift_target_y1_normal = float(lift_target_y1_normal)
        self.lift_blend_lambda = float(lift_blend_lambda)
        self.projected_residual_scale = float(projected_residual_scale)
        self.legacy_branch_scale = float(legacy_branch_scale)
        self.free_branch_scale = float(free_branch_scale)
        if use_projected_residual_branch is None:
            use_projected_residual_branch = self.time_parameterization == "legacy_plus_projected_tanh"
        self.use_projected_residual_branch = bool(use_projected_residual_branch)
        self.use_stem_conv = bool(use_stem_conv)
        self.use_tail_conv = bool(use_tail_conv)
        self.use_delta_refiner = bool(use_delta_refiner)

        coords, wall_mask = self._build_geometry(self.ny, self.nx, self.nz, self.Lx, self.Lz)
        self.register_buffer("coords", coords, persistent=False)
        self.register_buffer("wall_mask", wall_mask, persistent=False)
        self.register_buffer("wall_value", self._format_wall_value(wall_value), persistent=False)
        self.register_buffer("bc_projector", self._build_bc_projector(self.ny), persistent=False)

        in_dim = 3 + self.coords.shape[-1] + self.param_dim
        self.input_proj = nn.Sequential(nn.Linear(in_dim, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

        conv_hidden_dim = max(1, int(round(width * float(conv_hidden_factor))))
        if self.use_stem_conv:
            self.stem_conv = LocalConvBlock(width, conv_hidden_dim, conv_kernel_size, conv_y_padding_mode, zero_init_conv, conv_residual_scale)
        else:
            self.stem_conv = nn.Identity()

        self.blocks = nn.ModuleList(
            [
                ChannelFlowBlock(
                    width=width,
                    modes_x=modes_x,
                    modes_y=modes_y,
                    modes_z=modes_z,
                    ny=ny,
                    param_dim=param_dim,
                    factor=factor,
                    n_ff_layers=n_ff_layers,
                    zero_init_conditioning=zero_init_conditioning,
                    use_block_conv=use_block_conv,
                    conv_hidden_factor=conv_hidden_factor,
                    conv_kernel_size=conv_kernel_size,
                    conv_y_padding_mode=conv_y_padding_mode,
                    zero_init_conv=zero_init_conv,
                    conv_residual_scale=conv_residual_scale,
                )
                for _ in range(n_layers)
            ]
        )

        if self.use_tail_conv:
            self.tail_conv = LocalConvBlock(width, conv_hidden_dim, conv_kernel_size, conv_y_padding_mode, zero_init_conv, conv_residual_scale)
        else:
            self.tail_conv = nn.Identity()

        self.temporal_decoder = TemporalDecoder(width, output_steps=output_steps, out_channels=3)
        if self.use_projected_residual_branch:
            self.temporal_decoder_free = TemporalDecoder(width, output_steps=output_steps, out_channels=3)
        else:
            self.temporal_decoder_free = None

        if self.use_delta_refiner:
            self.delta_refiner = DeltaRefiner(
                channels=3,
                hidden_dim=int(delta_refiner_hidden or max(8, width // 2)),
                kernel_size=conv_kernel_size,
                y_padding_mode=conv_y_padding_mode,
                zero_init=zero_init_conv,
                residual_scale=conv_residual_scale,
            )
        else:
            self.delta_refiner = nn.Identity()

        self._init_output_heads()

    @staticmethod
    def _format_wall_value(wall_value: float | Sequence[float] | torch.Tensor | None) -> torch.Tensor:
        if wall_value is None:
            return torch.empty(0, dtype=torch.float32)
        if isinstance(wall_value, torch.Tensor):
            value = wall_value.detach().to(dtype=torch.float32).flatten()
        elif isinstance(wall_value, Sequence) and not isinstance(wall_value, (str, bytes)):
            value = torch.tensor(list(wall_value), dtype=torch.float32).flatten()
        else:
            value = torch.tensor([float(wall_value)], dtype=torch.float32)
        if value.numel() == 1:
            value = value.repeat(3)
        if value.numel() != 3:
            raise ValueError("wall_value must be None, a scalar, or a sequence/tensor with 3 values")
        return value.view(1, 1, 1, 1, 3, 1)

    @staticmethod
    def _cheb_lobatto_diff_matrix(ny: int) -> tuple[torch.Tensor, torch.Tensor]:
        if ny < 2:
            raise ValueError("ny must be >= 2")
        n = ny - 1
        j = torch.arange(ny, dtype=torch.float64)
        y = torch.cos(torch.pi * j / n)
        c = torch.ones(ny, dtype=torch.float64)
        c[0] = 2.0
        c[-1] = 2.0
        c = c * ((-1.0) ** j)
        y_col = y[:, None]
        d_y = y_col - y_col.T
        d = (c[:, None] / c[None, :]) / (d_y + torch.eye(ny, dtype=torch.float64))
        d = d - torch.diag(torch.diag(d))
        d = d + torch.diag(-d.sum(dim=1))
        return y.to(torch.float32), d.to(torch.float32)

    @staticmethod
    def _build_bc_projector(ny: int) -> torch.Tensor:
        if ny < 5:
            raise ValueError("ny must be >= 5 to enforce value and derivative boundary constraints")
        _, dy = ChannelFFNOTeacher._cheb_lobatto_diff_matrix(ny)
        dy64 = dy.to(torch.float64)
        c = torch.zeros(4, ny, dtype=torch.float64)
        c[0, 0] = 1.0
        c[1, -1] = 1.0
        c[2, :] = dy64[0, :]
        c[3, :] = dy64[-1, :]
        eye = torch.eye(ny, dtype=torch.float64)
        p = eye - c.T @ torch.linalg.solve(c @ c.T, c)
        return p.to(torch.float32).contiguous()

    @staticmethod
    def _build_geometry(ny: int, nx: int, nz: int, Lx: float, Lz: float) -> tuple[torch.Tensor, torch.Tensor]:
        k = torch.arange(ny, dtype=torch.float32)
        y = torch.cos(math.pi * k / max(1, ny - 1))
        x = torch.arange(nx, dtype=torch.float32) * (Lx / nx)
        z = torch.arange(nz, dtype=torch.float32) * (Lz / nz)
        yv = y.view(1, ny, 1, 1, 1).expand(1, ny, nx, nz, 1)
        d_wall = (1.0 - torch.abs(yv)).clamp_min(0.0)
        sinx = torch.sin(2.0 * math.pi * x / max(Lx, 1e-6)).view(1, 1, nx, 1, 1).expand(1, ny, nx, nz, 1)
        cosx = torch.cos(2.0 * math.pi * x / max(Lx, 1e-6)).view(1, 1, nx, 1, 1).expand(1, ny, nx, nz, 1)
        sinz = torch.sin(2.0 * math.pi * z / max(Lz, 1e-6)).view(1, 1, 1, nz, 1).expand(1, ny, nx, nz, 1)
        cosz = torch.cos(2.0 * math.pi * z / max(Lz, 1e-6)).view(1, 1, 1, nz, 1).expand(1, ny, nx, nz, 1)
        coords = torch.cat([yv, d_wall, sinx, cosx, sinz, cosz], dim=-1)
        wall_mask = torch.ones(1, ny, 1, 1, 1, 1, dtype=torch.float32)
        wall_mask[:, 0, :, :, :, :] = 0.0
        wall_mask[:, -1, :, :, :, :] = 0.0
        return coords.contiguous(), wall_mask.contiguous()

    def _init_output_heads(self) -> None:
        final = self.temporal_decoder.mlp[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        if self.temporal_decoder_free is not None:
            final_free = self.temporal_decoder_free.mlp[-1]
            nn.init.zeros_(final_free.weight)
            nn.init.zeros_(final_free.bias)

    def set_geometry(self, Lx: float, Lz: float) -> None:
        self.Lx = float(Lx)
        self.Lz = float(Lz)
        coords, wall_mask = self._build_geometry(self.ny, self.nx, self.nz, self.Lx, self.Lz)
        self.coords = coords.to(device=self.coords.device, dtype=self.coords.dtype)
        self.wall_mask = wall_mask.to(device=self.wall_mask.device, dtype=self.wall_mask.dtype)

    def _time_scale(self, u0: torch.Tensor) -> torch.Tensor:
        ts = torch.linspace(1.0 / self.output_steps, 1.0, self.output_steps, device=u0.device, dtype=u0.dtype)
        return ts.view(1, 1, 1, 1, 1, self.output_steps)

    def _base_lift(self, u0: torch.Tensor, kind: str, target_y1: float | None = None) -> torch.Tensor:
        y = self.coords[..., 0:1].to(device=u0.device, dtype=u0.dtype)
        phi = (1.0 - y.square()).clamp_min(0.0)
        legacy = phi.square()
        if kind == "legacy":
            lift = legacy
        elif kind == "linear":
            lift = phi
        elif kind == "absquadratic":
            lift = (1.0 - y.abs()).clamp_min(0.0).square()
        elif kind in {"rational", "exponential"}:
            if target_y1 is None:
                target_y1 = self.lift_target_y1
            # r is the desired lift value at the first off-wall Cheb point.
            r = float(max(min(float(target_y1), 0.999), 1.0e-12))
            s1 = legacy[:, 1:2, :1, :1, :].detach().clamp_min(1.0e-30)
            if kind == "rational":
                eps = s1 * ((1.0 - r) / r)
                lift = legacy / (legacy + eps)
            else:
                eps = -s1 / math.log(1.0 - r)
                lift = 1.0 - torch.exp(-legacy / eps)
        else:
            raise ValueError(f"Unknown lift kind: {kind}")
        lift = lift.clone()
        lift[:, 0, :, :, :] = 0.0
        lift[:, -1, :, :, :] = 0.0
        return lift

    def _lift_mask(self, u0: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        mode = mode or self.time_parameterization
        if mode == "legacy_lift_tanh":
            lift = self._base_lift(u0, "legacy")
            mask = lift.repeat(1, 1, 1, 1, 3)
        elif mode == "linear_lift_tanh":
            lift = self._base_lift(u0, "linear")
            mask = lift.repeat(1, 1, 1, 1, 3)
        elif mode == "absquadratic_lift_tanh":
            lift = self._base_lift(u0, "absquadratic")
            mask = lift.repeat(1, 1, 1, 1, 3)
        elif mode == "rational_lift_tanh":
            lift = self._base_lift(u0, "rational", self.lift_target_y1)
            mask = lift.repeat(1, 1, 1, 1, 3)
        elif mode == "exponential_lift_tanh":
            lift = self._base_lift(u0, "exponential", self.lift_target_y1)
            mask = lift.repeat(1, 1, 1, 1, 3)
        elif mode == "component_rational_lift_tanh":
            tangent = self._base_lift(u0, "rational", self.lift_target_y1_tangent)
            normal = self._base_lift(u0, "rational", self.lift_target_y1_normal)
            mask = torch.cat([tangent, normal, tangent], dim=-1)
        elif mode == "component_exponential_lift_tanh":
            tangent = self._base_lift(u0, "exponential", self.lift_target_y1_tangent)
            normal = self._base_lift(u0, "exponential", self.lift_target_y1_normal)
            mask = torch.cat([tangent, normal, tangent], dim=-1)
        elif mode == "component_lift_blend_tanh":
            lam = float(max(min(self.lift_blend_lambda, 1.0), 0.0))
            legacy = self._base_lift(u0, "legacy")
            linear = self._base_lift(u0, "linear")
            tangent = (1.0 - lam) * legacy + lam * linear
            normal = legacy
            mask = torch.cat([tangent, normal, tangent], dim=-1)
        else:
            raise ValueError(f"Mode {mode} does not use a lift mask")
        return mask.unsqueeze(-1)

    def _project_y_bc(self, delta: torch.Tensor) -> torch.Tensor:
        # delta: [B, Ny, Nx, Nz, C, T]. Applies the same projector to all components.
        p = self.bc_projector.to(device=delta.device, dtype=delta.dtype)
        return torch.einsum("ij,bjxzct->bixzct", p, delta)

    def _apply_wall_bc(self, pred: torch.Tensor) -> torch.Tensor:
        if not self.enforce_wall:
            return pred
        mask = self.wall_mask.to(device=pred.device, dtype=pred.dtype)
        if self.wall_value.numel() == 0:
            wall_value = pred.new_zeros(1, 1, 1, 1, 3, 1)
        else:
            wall_value = self.wall_value.to(device=pred.device, dtype=pred.dtype)
        pred = pred * mask + wall_value * (1.0 - mask)
        if self.use_v_bc_projector:
            # Optional: also enforce v=0 and D_y v=0 at walls in the discrete Cheb sense.
            p = self.bc_projector.to(device=pred.device, dtype=pred.dtype)
            v = pred[:, :, :, :, 1, :]
            wall_v = wall_value[:, :, :, :, 1, :]
            v_centered = v - wall_v
            v_projected = torch.einsum("ij,bjxzt->bixzt", p, v_centered) + wall_v
            pred = pred.clone()
            pred[:, :, :, :, 1, :] = v_projected
            pred = pred * mask + wall_value * (1.0 - mask)
        return pred

    def _decode_delta(self, h: torch.Tensor, u0: torch.Tensor) -> torch.Tensor:
        raw = self.temporal_decoder(h)
        if self.use_delta_refiner:
            raw = self.delta_refiner(raw)

        mode = self.time_parameterization
        time_scale = self._time_scale(u0)

        if mode == "old_ramp_tanh":
            return self.update_scale * torch.tanh(raw) * time_scale
        if mode == "cumsum_tanh":
            step = (self.update_scale / self.output_steps) * torch.tanh(raw)
            return torch.cumsum(step, dim=-1)
        if mode in {
            "legacy_lift_tanh",
            "linear_lift_tanh",
            "absquadratic_lift_tanh",
            "rational_lift_tanh",
            "exponential_lift_tanh",
            "component_rational_lift_tanh",
            "component_exponential_lift_tanh",
            "component_lift_blend_tanh",
        }:
            mask = self._lift_mask(u0, mode)
            return self.update_scale * torch.tanh(raw) * time_scale * mask
        if mode == "projected_ramp_tanh":
            projected = self._project_y_bc(torch.tanh(raw))
            return self.update_scale * projected * time_scale
        if mode == "projected_cumsum_tanh":
            projected = self._project_y_bc(torch.tanh(raw))
            step = (self.update_scale / self.output_steps) * projected
            return torch.cumsum(step, dim=-1)
        if mode == "legacy_plus_projected_tanh":
            legacy_mask = self._lift_mask(u0, "legacy_lift_tanh")
            legacy_delta = self.update_scale * torch.tanh(raw) * time_scale * legacy_mask
            if self.temporal_decoder_free is not None:
                free_raw = self.temporal_decoder_free(h)
                if self.use_delta_refiner:
                    free_raw = self.delta_refiner(free_raw)
            else:
                free_raw = raw
            free_projected = self._project_y_bc(torch.tanh(free_raw))
            free_delta = self.update_scale * free_projected * time_scale
            return self.legacy_branch_scale * legacy_delta + self.free_branch_scale * self.projected_residual_scale * free_delta
        raise ValueError(f"Unsupported time_parameterization: {mode}")

    def forward(self, u0: torch.Tensor, param: torch.Tensor, inference: bool = False) -> torch.Tensor:
        if u0.ndim != 5:
            raise ValueError(f"u0 must have shape [B, Ny, Nx, Nz, 3], got {tuple(u0.shape)}")
        if u0.shape[1] != self.ny or u0.shape[2] != self.nx or u0.shape[3] != self.nz:
            raise ValueError(f"Expected spatial shape [{self.ny}, {self.nx}, {self.nz}], got {list(u0.shape[1:4])}")
        if u0.shape[-1] != 3:
            raise ValueError(f"Expected 3 velocity channels, got {u0.shape[-1]}")
        if param.ndim != 2 or param.shape[-1] != self.param_dim:
            raise ValueError(f"param must have shape [B, {self.param_dim}], got {tuple(param.shape)}")
        if param.shape[0] != u0.shape[0]:
            raise ValueError("u0 and param must have the same batch size")

        b = u0.shape[0]
        coords = self.coords.to(device=u0.device, dtype=u0.dtype).expand(b, -1, -1, -1, -1)
        param_grid = param.view(b, 1, 1, 1, self.param_dim).expand(-1, self.ny, self.nx, self.nz, -1)
        h = torch.cat([u0, coords, param_grid], dim=-1)
        h = self.input_proj(h)
        if self.use_stem_conv:
            h = h + self.stem_conv(h)
        for block in self.blocks:
            h = block(h, param)
        if self.use_tail_conv:
            h = h + self.tail_conv(h)

        delta = self._decode_delta(h, u0)
        pred = u0.unsqueeze(-1) + delta
        pred = self._apply_wall_bc(pred)
        if inference:
            return pred[..., -1]
        return pred


# Backward-compatible alias for existing training / analysis pipelines.
ChannelFFNOFinetune = ChannelFFNOTeacher
