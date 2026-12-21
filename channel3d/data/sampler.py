import math
import os

import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class Init_generation(object):
    """
    Generate divergence-free 3D channel-flow initial conditions on
    Omega = [-1, 1]_y x [0, Lx)_x x [0, Lz)_z.

    The field is built from two scalar potentials psi and phi:
        u = U(y) + d_y psi,
        v = -d_x psi - d_z phi,
        w = d_y phi,
    which makes div(u,v,w) = 0 up to numerical precision.

    x,z are periodic and y is non-periodic. The wall factor (1-y^2)^2 makes
    psi, phi and their y-derivatives vanish at y = +/-1, so the velocity is
    approximately no-slip at the walls. We explicitly zero the two wall planes
    at the end for robustness.
    """

    def __init__(
        self,
        size=None,
        ny=None,
        nx=None,
        nz=None,
        dim=3,
        alpha=4,
        tau=8,
        sigma=None,
        boundary="channel",
        device=None,
        Lx=2 * math.pi,
        Lz=math.pi,
        bulk=1.0,
        noise=0.15,
        num_terms=12,
        max_mode_x=4,
        max_mode_y=4,
        max_mode_z=4,
        profile_kind="parabolic",
    ):
        if dim != 3:
            raise ValueError("Init_generation for channel flow only supports dim=3")

        self.dim = dim
        self.device = device
        if size is not None:
            ny = size if ny is None else ny
            nx = size if nx is None else nx
            nz = size if nz is None else nz
        if ny is None or nx is None or nz is None:
            raise ValueError("Init_generation needs ny, nx, nz or a legacy size")

        self.ny = int(ny)
        self.nx = int(nx)
        self.nz = int(nz)
        self.boundary = boundary
        self.Lx = Lx
        self.Lz = Lz
        self.bulk = bulk
        self.noise = noise
        self.num_terms = num_terms
        self.max_mode_x = max_mode_x
        self.max_mode_y = max_mode_y
        self.max_mode_z = max_mode_z
        self.profile_kind = profile_kind

        dtype = torch.float32
        self.y, self.D1 = self._cheb_diff_matrix(self.ny, device=device, dtype=dtype)
        self.x = torch.arange(self.nx, device=device, dtype=dtype) * (Lx / self.nx)
        self.z = torch.arange(self.nz, device=device, dtype=dtype) * (Lz / self.nz)
        self.theta = torch.arccos(self.y.clamp(-1.0, 1.0))
        self.wall = ((1.0 - self.y ** 2).clamp_min(0.0) ** 2).view(1, self.ny, 1, 1)

        # Keep these attributes so the class still resembles your periodic sampler.
        self.alpha = alpha
        self.tau = tau
        self.sigma = sigma
        self.last_bulk = None

    @staticmethod
    def _cheb_diff_matrix(n, device=None, dtype=torch.float32):
        if n < 2:
            raise ValueError("size must be >= 2")
        k = torch.arange(n, device=device, dtype=dtype)
        x = torch.cos(math.pi * k / (n - 1))
        c = torch.ones(n, device=device, dtype=dtype)
        c[0] = 2.0
        c[-1] = 2.0
        sign = torch.ones(n, device=device, dtype=dtype)
        sign[1::2] = -1.0
        c = c * sign
        X = x.unsqueeze(1)
        dX = X - X.transpose(0, 1)
        I = torch.eye(n, device=device, dtype=dtype)
        D = (c.unsqueeze(1) / c.unsqueeze(0)) / (dX + I)
        D = D - torch.diag(torch.sum(D, dim=1))
        return x, D

    def dy(self, field):
        # field: [B, Ny, Nx, Nz]
        b = field.shape[0]
        x = field.reshape(b, self.ny, -1)
        out = torch.einsum('ij,bjk->bik', self.D1.to(field.device, field.dtype), x)
        return out.reshape(field.shape)

    def dx(self, field):
        fhat = torch.fft.fft(field, dim=2, norm='ortho')
        kx = 2.0 * math.pi * torch.fft.fftfreq(self.nx, d=self.Lx / self.nx, device=field.device)
        out = torch.fft.ifft(1j * kx.view(1, 1, self.nx, 1) * fhat, dim=2, norm='ortho').real
        return out

    def dz(self, field):
        fhat = torch.fft.fft(field, dim=3, norm='ortho')
        kz = 2.0 * math.pi * torch.fft.fftfreq(self.nz, d=self.Lz / self.nz, device=field.device)
        out = torch.fft.ifft(1j * kz.view(1, 1, 1, self.nz) * fhat, dim=3, norm='ortho').real
        return out

    def _bulk_mean_y(self, field_y):
        # Chebyshev-Lobatto points are nonuniform in physical y, so the bulk
        # mean must be integrated against the actual y coordinates.
        y = self.y.to(device=field_y.device, dtype=field_y.dtype)
        return 0.5 * torch.trapz(field_y.flip(0), x=y.flip(0))

    def _base_profile(self, bulk_velocity):
        y = self.y.to(self.device)
        if self.profile_kind == 'powerlaw':
            d = (1.0 - torch.abs(y)).clamp_min(1e-4)
            shape = d.pow(1.0 / 7.0)
        else:
            shape = (1.0 - y * y).clamp_min(0.0)
        mean_shape = self._bulk_mean_y(shape)
        shape = shape / mean_shape.clamp_min(1e-6)
        return bulk_velocity.view(-1, 1, 1, 1) * shape.view(1, self.ny, 1, 1)

    def sample(self, N):
        # Keep a "sample" method for interface similarity. This returns a scalar potential.
        amp = torch.full((N,), float(self.noise), device=self.device, dtype=torch.float32)
        return self._random_scalar_potential(N, amp)

    def _random_scalar_potential(self, N, amplitude):
        psi = torch.zeros(N, self.ny, self.nx, self.nz, device=self.device, dtype=torch.float32)
        theta = self.theta.view(1, self.ny, 1, 1)
        x = self.x.view(1, 1, self.nx, 1)
        z = self.z.view(1, 1, 1, self.nz)

        for _ in range(self.num_terms):
            ky = torch.randint(0, self.max_mode_y + 1, (N, 1, 1, 1), device=self.device)
            kx = torch.randint(1, self.max_mode_x + 1, (N, 1, 1, 1), device=self.device)
            kz = torch.randint(0, self.max_mode_z + 1, (N, 1, 1, 1), device=self.device)
            phase = 2.0 * math.pi * torch.rand(N, 1, 1, 1, device=self.device)
            coeff = torch.randn(N, 1, 1, 1, device=self.device)
            cheb = torch.cos(ky.float() * theta)
            arg = 2.0 * math.pi * kx.float() * x / self.Lx + 2.0 * math.pi * kz.float() * z / self.Lz + phase
            psi = psi + coeff * self.wall * cheb * torch.cos(arg)

        psi = psi / math.sqrt(float(max(1, self.num_terms)))
        psi = amplitude.view(-1, 1, 1, 1) * psi
        return psi

    def get_divergence_free_field(self, N):
        if isinstance(self.bulk, (tuple, list)):
            lo, hi = float(self.bulk[0]), float(self.bulk[1])
            bulk_velocity = torch.empty(N, device=self.device, dtype=torch.float32).uniform_(lo, hi)
        else:
            bulk_velocity = torch.full((N,), float(self.bulk), device=self.device, dtype=torch.float32)

        amp = torch.full((N,), float(self.noise), device=self.device, dtype=torch.float32)
        psi = self._random_scalar_potential(N, amp)
        phi = self._random_scalar_potential(N, amp)

        v_x = self.dy(psi) + self._base_profile(bulk_velocity)
        v_y = -self.dx(psi) - self.dz(phi)
        v_z = self.dy(phi)

        # Explicitly enforce no-slip on the two wall planes.
        v_x[:, 0, ...] = 0.0
        v_x[:, -1, ...] = 0.0
        v_y[:, 0, ...] = 0.0
        v_y[:, -1, ...] = 0.0
        v_z[:, 0, ...] = 0.0
        v_z[:, -1, ...] = 0.0

        self.last_bulk = bulk_velocity.detach().clone()
        return v_x, v_y, v_z
