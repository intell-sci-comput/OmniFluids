from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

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


def _stride_triple(value: int | Iterable[int]) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    values = tuple(int(v) for v in value)
    if len(values) != 3:
        raise ValueError("stride must be an int or an iterable of length 3")
    return values


class XZPeriodicConv3d(nn.Module):
    """3D convolution for channels-last tensors [B, Ny, Nx, Nz, C].

    Padding convention:
    - x and z are periodic, so circular padding is used in x/z.
    - y is wall-normal and non-periodic, so replicate/reflect/constant padding is used in y.

    Internally Conv3d uses [B, C, D, H, W] = [B, C, Ny, Nx, Nz].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Iterable[int] = 3,
        stride: int | Iterable[int] = 1,
        bias: bool = True,
        y_padding_mode: str = "replicate",
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        ky, kx, kz = _triple(kernel_size)
        sy, sx, sz = _stride_triple(stride)
        for name, k in [("ky", ky), ("kx", kx), ("kz", kz)]:
            if k < 1 or k % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer, got {k}")
        for name, s in [("sy", sy), ("sx", sx), ("sz", sz)]:
            if s < 1:
                raise ValueError(f"{name} must be positive, got {s}")
        if y_padding_mode not in {"replicate", "reflect", "constant"}:
            raise ValueError("y_padding_mode must be 'replicate', 'reflect', or 'constant'")

        self.kernel_size = (ky, kx, kz)
        self.stride = (sy, sx, sz)
        self.pad_y = ky // 2
        self.pad_x = kx // 2
        self.pad_z = kz // 2
        self.y_padding_mode = y_padding_mode
        self.conv = nn.Conv3d(
            int(in_channels),
            int(out_channels),
            kernel_size=(ky, kx, kz),
            stride=(sy, sx, sz),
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
            x = F.pad(
                x,
                (self.pad_z, self.pad_z, self.pad_x, self.pad_x, 0, 0),
                mode="circular",
            )
        if self.pad_y > 0:
            if self.y_padding_mode == "constant":
                x = F.pad(x, (0, 0, 0, 0, self.pad_y, self.pad_y), mode="constant", value=0.0)
            else:
                x = F.pad(x, (0, 0, 0, 0, self.pad_y, self.pad_y), mode=self.y_padding_mode)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, Ny, Nx, Nz, C]
        out_dtype = x.dtype
        x_work = x.float().permute(0, 4, 1, 2, 3).contiguous()
        out = self.conv(self._pad(x_work))
        out = out.permute(0, 2, 3, 4, 1).contiguous()
        return out.to(dtype=out_dtype)


class ConvBlock(nn.Module):
    """Small local conv block for channels-last 3D fields."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Iterable[int] = 3,
        stride: int | Iterable[int] = 1,
        y_padding_mode: str = "replicate",
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(in_channels)
        self.conv1 = XZPeriodicConv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            y_padding_mode=y_padding_mode,
        )
        self.norm2 = nn.LayerNorm(out_channels)
        self.conv2 = XZPeriodicConv3d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            y_padding_mode=y_padding_mode,
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.act(self.norm1(x)))
        x = self.conv2(self.act(self.norm2(x)))
        return x


class ShallowUNetDelta(nn.Module):
    """Shallow local U-Net branch B for high-frequency residual increments.

    Input layout:  [B, Ny, Nx, Nz, in_channels]
    Output layout: [B, Ny, Nx, Nz, 3, output_steps]

    The downsample/upsample path only downsamples x and z. Ny is preserved to avoid
    mixing wall nodes by pooling in the wall-normal direction.
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        output_steps: int,
        out_channels: int = 3,
        kernel_size: int | Iterable[int] = 3,
        y_padding_mode: str = "replicate",
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
        self.output_steps = int(output_steps)
        self.out_channels = int(out_channels)
        base = int(base_channels)
        if base < 1:
            raise ValueError("base_channels must be positive")

        self.enc = ConvBlock(
            in_channels,
            base,
            kernel_size=kernel_size,
            stride=1,
            y_padding_mode=y_padding_mode,
        )
        self.down = ConvBlock(
            base,
            2 * base,
            kernel_size=kernel_size,
            stride=(1, 2, 2),
            y_padding_mode=y_padding_mode,
        )
        self.bottleneck = ConvBlock(
            2 * base,
            2 * base,
            kernel_size=kernel_size,
            stride=1,
            y_padding_mode=y_padding_mode,
        )
        self.up = ConvBlock(
            3 * base,
            base,
            kernel_size=kernel_size,
            stride=1,
            y_padding_mode=y_padding_mode,
        )
        self.out_norm = nn.LayerNorm(base)
        self.out_conv = XZPeriodicConv3d(
            base,
            out_channels * output_steps,
            kernel_size=1,
            stride=1,
            y_padding_mode=y_padding_mode,
            zero_init=zero_init_output,
        )

    @staticmethod
    def _resize_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        # x, ref: [B, Ny, Nx, Nz, C]
        size = tuple(int(v) for v in ref.shape[1:4])
        x_cf = x.permute(0, 4, 1, 2, 3).contiguous()
        x_cf = F.interpolate(x_cf, size=size, mode="trilinear", align_corners=False)
        return x_cf.permute(0, 2, 3, 4, 1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, ny, nx, nz, _ = x.shape
        skip = self.enc(x)
        h = self.down(skip)
        h = self.bottleneck(h)
        h = self._resize_like(h, skip)
        h = torch.cat([h, skip], dim=-1)
        h = self.up(h)
        h = self.out_conv(self.out_norm(h))
        h = h.reshape(b, ny, nx, nz, self.output_steps, self.out_channels)
        h = h.permute(0, 1, 2, 3, 5, 4).contiguous()
        return h


class SpectralConvXZ(nn.Module):
    """Fourier mixing in the periodic x-z directions.

    Input and output layout: [B, Ny, Nx, Nz, C].
    Each y plane is transformed independently in x-z.
    """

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
        return torch.einsum("bixz,ioxz->boxz", x_ft, torch.view_as_complex(weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, Ny, Nx, Nz, C]
        out_dtype = x.dtype
        b, ny, nx, nz, c = x.shape
        x_work = x.float().permute(0, 1, 4, 2, 3).reshape(b * ny, c, nx, nz)
        x_ft = torch.fft.rfftn(x_work, dim=(-2, -1), norm="ortho")
        out_ft = x_ft.new_zeros(b * ny, self.out_channels, nx, nz // 2 + 1)

        mx = min(self.modes_x, nx)
        mz = min(self.modes_z, nz // 2 + 1)
        if mx > 0 and mz > 0:
            out_ft[:, :, :mx, :mz] = self.compl_mul2d(x_ft[:, :, :mx, :mz], self.weight_pos[:, :, :mx, :mz])
            out_ft[:, :, -mx:, :mz] = self.compl_mul2d(x_ft[:, :, -mx:, :mz], self.weight_neg[:, :, :mx, :mz])

        out = torch.fft.irfftn(out_ft, s=(nx, nz), dim=(-2, -1), norm="ortho")
        out = out.reshape(b, ny, self.out_channels, nx, nz).permute(0, 1, 3, 4, 2)
        return out.to(dtype=out_dtype)


class SpectralConvYCheb(nn.Module):
    """Chebyshev spectral mixing in the wall-normal y direction."""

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
        # x: [B, Ny, Nx, Nz, C]
        out_dtype = x.dtype
        b, ny, nx, nz, c = x.shape
        if ny != self.ny:
            raise ValueError(f"Expected Ny={self.ny}, got Ny={ny}")

        x_work = x.float().permute(0, 2, 3, 4, 1).reshape(b * nx * nz, c, ny)
        analysis = self.analysis.to(device=x_work.device, dtype=x_work.dtype)
        basis = self.basis.to(device=x_work.device, dtype=x_work.dtype)
        weight = self.weight.to(dtype=x_work.dtype)
        coeff = torch.einsum("my,bcy->bcm", analysis, x_work)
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
    ) -> None:
        super().__init__()
        self.spectral_xz = SpectralConvXZ(width, width, modes_x, modes_z)
        self.spectral_y = SpectralConvYCheb(width, width, ny=ny, modes_y=modes_y)
        self.local = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.ff = FeedForward(width, factor=factor, n_layers=n_ff_layers, layer_norm=False)

        self.cond = nn.Sequential(
            nn.Linear(param_dim, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, 2 * width),
        )
        if zero_init_conditioning:
            nn.init.zeros_(self.cond[-1].weight)
            nn.init.zeros_(self.cond[-1].bias)

    def forward(self, x: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.cond(param).chunk(2, dim=-1)
        gamma = gamma.view(param.shape[0], 1, 1, 1, -1)
        beta = beta.view(param.shape[0], 1, 1, 1, -1)
        mixed = self.spectral_xz(x) + self.spectral_y(x) + self.local(x)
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
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for step in range(self.output_steps):
            h = x + self.time_embed[step].view(1, 1, 1, 1, self.width)
            outputs.append(self.mlp(h))
        return torch.stack(outputs, dim=-1).contiguous()


class ChannelFFNOTeacher(nn.Module):
    """A + B channel-flow model.

    A is the existing FNO/Cheb branch. B is a shallow local U-Net branch that predicts
    high-frequency residual increments. Final output is

        pred = u0 + update_scale * (delta_A + unet_scale * delta_B)

    The U-Net branch output can be constrained with wall-only, rational, or component
    rational boundary masks before addition. A final wall-value clamp is also applied.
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
        output_steps: int = 10,
        n_layers: int = 6,
        factor: int = 4,
        n_ff_layers: int = 2,
        update_scale: float = 1.0,
        Lx: float = 2 * math.pi,
        Lz: float = math.pi,
        wall_value: float | Sequence[float] | torch.Tensor | None = 0.0,
        zero_init_conditioning: bool = True,
        enforce_wall: bool = True,
        use_unet_branch: bool = True,
        unet_base_channels: int | None = None,
        unet_kernel_size: int | Iterable[int] = 3,
        unet_y_padding_mode: str = "replicate",
        unet_scale: float = 1.0,
        unet_zero_init: bool = True,
        unet_bc_mode: str = "component_rational_lift",
        unet_lift_target_y1: float = 1.0e-4,
        unet_lift_target_y1_tangent: float = 1.0e-3,
        unet_lift_target_y1_normal: float = 5.0e-5,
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
        self.use_unet_branch = bool(use_unet_branch)
        self.unet_scale = float(unet_scale)
        self.unet_bc_mode = str(unet_bc_mode)
        self.unet_lift_target_y1 = float(unet_lift_target_y1)
        self.unet_lift_target_y1_tangent = float(unet_lift_target_y1_tangent)
        self.unet_lift_target_y1_normal = float(unet_lift_target_y1_normal)

        coords, wall_mask, y_nodes = self._build_geometry(self.ny, self.nx, self.nz, self.Lx, self.Lz)
        self.register_buffer("coords", coords, persistent=False)
        self.register_buffer("wall_mask", wall_mask, persistent=False)
        self.register_buffer("y_nodes", y_nodes, persistent=False)
        self.register_buffer("wall_value", self._format_wall_value(wall_value), persistent=False)

        in_dim = 3 + self.coords.shape[-1] + self.param_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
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
                )
                for _ in range(n_layers)
            ]
        )
        self.temporal_decoder = TemporalDecoder(width, output_steps=output_steps, out_channels=3)
        self._init_output_head()

        if self.use_unet_branch:
            base_ch = int(unet_base_channels or max(8, width // 2))
            self.unet_branch = ShallowUNetDelta(
                in_channels=in_dim,
                base_channels=base_ch,
                output_steps=output_steps,
                out_channels=3,
                kernel_size=unet_kernel_size,
                y_padding_mode=unet_y_padding_mode,
                zero_init_output=unet_zero_init,
            )
        else:
            self.unet_branch = None

    @staticmethod
    def _format_wall_value(
        wall_value: float | Sequence[float] | torch.Tensor | None,
    ) -> torch.Tensor:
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

    def _init_output_head(self) -> None:
        final = self.temporal_decoder.mlp[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def set_geometry(self, Lx: float, Lz: float) -> None:
        self.Lx = float(Lx)
        self.Lz = float(Lz)
        coords, wall_mask, y_nodes = self._build_geometry(self.ny, self.nx, self.nz, self.Lx, self.Lz)
        self.coords = coords.to(device=self.coords.device, dtype=self.coords.dtype)
        self.wall_mask = wall_mask.to(device=self.wall_mask.device, dtype=self.wall_mask.dtype)
        self.y_nodes = y_nodes.to(device=self.y_nodes.device, dtype=self.y_nodes.dtype)

    @staticmethod
    def _build_geometry(
        ny: int,
        nx: int,
        nz: int,
        Lx: float,
        Lz: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        y_nodes = y.view(1, ny, 1, 1, 1).contiguous()
        return coords.contiguous(), wall_mask.contiguous(), y_nodes

    def _scalar_rational_lift(self, target_y1: float, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y = self.y_nodes.to(device=device, dtype=dtype)
        phi = (1.0 - y.square()).clamp_min(0.0)
        s = phi.square()
        if self.ny > 2:
            s1 = s[:, 1:2].detach().clamp_min(torch.as_tensor(1.0e-14, device=device, dtype=dtype))
        else:
            s1 = s.max().detach().clamp_min(torch.as_tensor(1.0e-14, device=device, dtype=dtype))
        r = min(max(float(target_y1), 1.0e-8), 0.5)
        eps = s1 * ((1.0 - r) / r)
        lift = s / (s + eps)
        lift = lift.clone()
        lift[:, 0, :, :, :] = 0.0
        lift[:, -1, :, :, :] = 0.0
        return lift

    def _scalar_legacy_lift(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y = self.y_nodes.to(device=device, dtype=dtype)
        lift = (1.0 - y.square()).clamp_min(0.0).square()
        lift = lift.clone()
        lift[:, 0, :, :, :] = 0.0
        lift[:, -1, :, :, :] = 0.0
        return lift

    def _delta_bc_mask(self, delta: torch.Tensor) -> torch.Tensor:
        # delta: [B, Ny, Nx, Nz, 3, T]
        mode = self.unet_bc_mode
        device = delta.device
        dtype = delta.dtype
        if mode in {"none", "identity", "off"}:
            return torch.ones(1, self.ny, 1, 1, 1, 1, device=device, dtype=dtype)
        if mode in {"wall", "wall_mask", "no_slip"}:
            return self.wall_mask.to(device=device, dtype=dtype)
        if mode in {"legacy", "legacy_lift"}:
            return self._scalar_legacy_lift(device=device, dtype=dtype).unsqueeze(-1)
        if mode in {"rational", "rational_lift"}:
            return self._scalar_rational_lift(self.unet_lift_target_y1, device=device, dtype=dtype).unsqueeze(-1)
        if mode in {"component_rational", "component_rational_lift"}:
            tangent = self._scalar_rational_lift(self.unet_lift_target_y1_tangent, device=device, dtype=dtype)
            normal = self._scalar_rational_lift(self.unet_lift_target_y1_normal, device=device, dtype=dtype)
            return torch.cat([tangent, normal, tangent], dim=-1).unsqueeze(-1)
        raise ValueError(
            "Unknown unet_bc_mode. Use one of: none, wall_mask, legacy_lift, "
            "rational_lift, component_rational_lift."
        )

    def _apply_delta_bc(self, delta: torch.Tensor) -> torch.Tensor:
        return delta * self._delta_bc_mask(delta)

    def _apply_wall_bc(self, pred: torch.Tensor) -> torch.Tensor:
        if not self.enforce_wall:
            return pred
        mask = self.wall_mask.to(device=pred.device, dtype=pred.dtype)
        if self.wall_value.numel() == 0:
            return pred * mask
        wall_value = self.wall_value.to(device=pred.device, dtype=pred.dtype)
        return pred * mask + wall_value * (1.0 - mask)

    def forward(self, u0: torch.Tensor, param: torch.Tensor, inference: bool = False) -> torch.Tensor:
        if u0.ndim != 5:
            raise ValueError(f"u0 must have shape [B, Ny, Nx, Nz, 3], got {tuple(u0.shape)}")
        if u0.shape[1] != self.ny or u0.shape[2] != self.nx or u0.shape[3] != self.nz:
            raise ValueError(
                f"Expected u0 spatial shape [Ny, Nx, Nz] = "
                f"[{self.ny}, {self.nx}, {self.nz}], got {list(u0.shape[1:4])}"
            )
        if u0.shape[-1] != 3:
            raise ValueError(f"Expected 3 velocity channels, got {u0.shape[-1]}")
        if param.ndim != 2 or param.shape[-1] != self.param_dim:
            raise ValueError(f"param must have shape [B, {self.param_dim}], got {tuple(param.shape)}")
        if param.shape[0] != u0.shape[0]:
            raise ValueError("u0 and param must have the same batch size")

        batch_size = u0.shape[0]
        coords = self.coords.to(device=u0.device, dtype=u0.dtype).expand(batch_size, -1, -1, -1, -1)
        param_grid = param.view(batch_size, 1, 1, 1, self.param_dim).expand(
            -1, self.ny, self.nx, self.nz, -1
        )
        model_input = torch.cat([u0, coords, param_grid], dim=-1)

        h = self.input_proj(model_input)
        for block in self.blocks:
            h = block(h, param)
        delta_a = self.temporal_decoder(h)

        if self.use_unet_branch and self.unet_branch is not None:
            delta_b = self.unet_branch(model_input)
            delta_b = self._apply_delta_bc(delta_b)
            delta = delta_a + self.unet_scale * delta_b
        else:
            delta = delta_a

        pred = u0.unsqueeze(-1) + self.update_scale * delta
        pred = self._apply_wall_bc(pred)
        if inference:
            return pred[..., -1]
        return pred


ChannelFFNOFinetune = ChannelFFNOTeacher
