import torch
import math
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

class Init_generation(object):
    def __init__(self, size, dim=3, alpha=4, tau=8, sigma=None, boundary="periodic", device=None):

        self.dim = dim
        self.device = device

        if sigma is None:
            sigma = 0.01*tau**(0.5*(2*alpha - self.dim))

        k_max = size//2

        if dim == 1:
            k = torch.cat((torch.arange(start=0, end=k_max, step=1, device=device), \
                           torch.arange(start=-k_max, end=0, step=1, device=device)), 0)

            self.sqrt_eig = size*math.sqrt(2.0)*sigma*((4*(math.pi**2)*(k**2) + tau**2)**(-alpha/2.0))
            self.sqrt_eig[0] = 0.0

        elif dim == 2:
            wavenumers = torch.cat((torch.arange(start=0, end=k_max, step=1, device=device), \
                                    torch.arange(start=-k_max, end=0, step=1, device=device)), 0).repeat(size,1)

            k_x = wavenumers.transpose(0,1)
            k_y = wavenumers

            self.sqrt_eig = (size**2)*math.sqrt(2.0)*sigma*((4*(math.pi**2)*(k_x**2 + k_y**2) + tau**2)**(-alpha/2.0))
            self.sqrt_eig[0,0] = 0.0

        elif dim == 3:
            wavenumers = torch.cat((torch.arange(start=0, end=k_max, step=1, device=device), \
                                    torch.arange(start=-k_max, end=0, step=1, device=device)), 0).repeat(size,size,1)

            k_x = wavenumers.transpose(1,2)
            k_y = wavenumers
            k_z = wavenumers.transpose(0,2)

            self.sqrt_eig = (size**3)*math.sqrt(2.0)*sigma*((k_x**2 + k_y**2 + k_z**2) + tau**2)**(-alpha/2.0)
            self.sqrt_eig[0,0,0] = 0.0

        self.size = []
        for j in range(self.dim):
            self.size.append(size)

        self.size = tuple(self.size)

    def sample(self, N):

        coeff = torch.randn(N, *self.size, dtype=torch.cfloat, device=self.device)
        coeff = self.sqrt_eig * coeff

        return torch.fft.ifftn(coeff, dim=list(range(-1, -self.dim - 1, -1))).real

    def get_divergence_free_field(self, N):
        """
        Generate a divergence-free velocity field by computing the curl of a random field.
        """
        # Step 1: Generate three scalar random fields for components of a vector field
        u_x = self.sample(N)
        u_y = self.sample(N)
        u_z = self.sample(N)

        # Step 2: Compute the curl to get a divergence-free velocity field
        size = self.size[0]
        grid = torch.fft.fftfreq(size, d=1/size).to(self.device)  # Frequency grid
        kx, ky, kz = torch.meshgrid(grid, grid, grid, indexing='ij')

        # Transform scalar fields to Fourier domain
        u_x_hat = torch.fft.fftn(u_x)
        u_y_hat = torch.fft.fftn(u_y)
        u_z_hat = torch.fft.fftn(u_z)

        # Compute curl in Fourier space
        curl_x_hat = 1j * (ky * u_z_hat - kz * u_y_hat)
        curl_y_hat = 1j * (kz * u_x_hat - kx * u_z_hat)
        curl_z_hat = 1j * (kx * u_y_hat - ky * u_x_hat)

        # Inverse Fourier transform to get the velocity field
        v_x = torch.fft.ifftn(curl_x_hat).real
        v_y = torch.fft.ifftn(curl_y_hat).real
        v_z = torch.fft.ifftn(curl_z_hat).real
        return v_x, v_y, v_z
