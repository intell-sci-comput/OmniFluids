import math
import unittest

import torch

from nse import navier_stokes_3d


class TestNSE(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        n = 12
        x = torch.arange(n, dtype=torch.float64) * (2 * math.pi / n)
        self.x, self.y, self.z = torch.meshgrid(x, x, x, indexing='ij')
        self.zero = torch.zeros(1, n, n, n, dtype=torch.float64)

    def test_frame_times_and_mean_mode(self):
        initial = torch.ones_like(self.zero)
        result, _, _, times = navier_stokes_3d(initial, self.zero, self.zero, 2.0, 0.73, 0.2, 7)
        self.assertTrue(torch.allclose(times, torch.arange(1, 8, dtype=torch.float64) * (0.73 / 7)))
        self.assertTrue(torch.allclose(result[..., -1], initial * math.exp(0.073), atol=2e-10))

    def test_fourth_order_linear(self):
        initial = torch.sin(self.y)[None]
        errors = []
        for h in (0.2, 0.1, 0.05):
            result, *_ = navier_stokes_3d(initial, self.zero, self.zero, 1.1, 1.0, h, 1)
            errors.append(torch.linalg.vector_norm(result[..., -1] - initial * math.exp(-1)).item())
        for a, b in zip(errors, errors[1:]):
            self.assertGreater(a / b, 14)
            self.assertLess(a / b, 20)

    def test_fourth_order_nonlinear(self):
        initial = (torch.sin(self.x)[None] * torch.cos(self.y)[None] * torch.cos(self.z)[None],
                   -torch.cos(self.x)[None] * torch.sin(self.y)[None] * torch.cos(self.z)[None], self.zero)
        reference = navier_stokes_3d(*initial, 0.05, 0.8, 0.00625, 1)
        errors = []
        for h in (0.1, 0.05, 0.025):
            result = navier_stokes_3d(*initial, 0.05, 0.8, h, 1)
            errors.append(torch.sqrt(sum((a[..., -1] - b[..., -1]).square().sum()
                                        for a, b in zip(result[:3], reference[:3]))).item())
        for a, b in zip(errors, errors[1:]):
            self.assertGreater(a / b, 12)
            self.assertLess(a / b, 20)

    def test_invalid_step(self):
        for h in (0.0, -1.0, math.nan):
            with self.assertRaises(ValueError):
                navier_stokes_3d(self.zero, self.zero, self.zero, 0.01, 1.0, h, 2)


if __name__ == '__main__':
    unittest.main()
