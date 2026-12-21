from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch


def cheb_lobatto_nodes(size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    k = torch.arange(size, device=device, dtype=dtype)
    return torch.cos(torch.pi * k / max(1, size - 1))


def cheb_barycentric_weights(size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.ones(size, device=device, dtype=dtype)
    weights[0] = 0.5
    weights[-1] = 0.5
    weights[1::2] *= -1.0
    return weights


def build_cheb_interp_matrix(
    n_src: int,
    n_dst: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x_src = cheb_lobatto_nodes(n_src, device=device, dtype=dtype)
    x_dst = cheb_lobatto_nodes(n_dst, device=device, dtype=dtype)
    weights = cheb_barycentric_weights(n_src, device=device, dtype=dtype)

    diff = x_dst[:, None] - x_src[None, :]
    close = diff.abs() < 1.0e-12
    frac = weights[None, :] / diff
    frac = torch.where(close, torch.zeros_like(frac), frac)
    mat = frac / frac.sum(dim=1, keepdim=True)

    if close.any():
        rows = close.any(dim=1)
        mat[rows] = 0.0
        match_idx = close[rows].float().argmax(dim=1)
        mat[rows, match_idx] = 1.0
    return mat


def project_y_interp(x: torch.Tensor, ny: int) -> torch.Tensor:
    if x.shape[1] == ny:
        return x.contiguous()
    mat = build_cheb_interp_matrix(x.shape[1], ny, device=x.device, dtype=x.dtype)
    work = x.reshape(x.shape[0], x.shape[1], -1)
    out = torch.einsum("ij,bjk->bik", mat, work)
    return out.reshape((x.shape[0], ny, *x.shape[2:])).contiguous()


def project_xz_even(x: torch.Tensor, nx: int, nz: int) -> torch.Tensor:
    if x.shape[2] == nx and x.shape[3] == nz:
        return x.contiguous()
    if x.shape[2] % nx != 0 or x.shape[3] % nz != 0:
        raise ValueError(
            f"Expected integer periodic downsampling ratios for x/z, got "
            f"{x.shape[2]}->{nx} and {x.shape[3]}->{nz}."
        )
    step_x = x.shape[2] // nx
    step_z = x.shape[3] // nz
    idx_x = torch.arange(0, x.shape[2], step_x)
    idx_z = torch.arange(0, x.shape[3], step_z)
    return x[:, :, idx_x][:, :, :, idx_z].contiguous()


def downsample_spatial_field(x: torch.Tensor, ny: int, nx: int, nz: int) -> torch.Tensor:
    x = project_xz_even(x, nx, nz)
    x = project_y_interp(x, ny)
    return x.contiguous()


def load_payload(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Downsample channel3dv7 sample payload spatially.")
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--ny", required=True, type=int)
    parser.add_argument("--nx", required=True, type=int)
    parser.add_argument("--nz", required=True, type=int)
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = load_payload(input_path)
    sample = payload["sample"] if isinstance(payload, dict) and "sample" in payload else payload

    sample = dict(sample)
    source_shape = list(sample["trajectory_true"].shape[1:4])
    sample["u0"] = downsample_spatial_field(sample["u0"].float(), args.ny, args.nx, args.nz)
    sample["uT"] = downsample_spatial_field(sample["uT"].float(), args.ny, args.nx, args.nz)
    sample["trajectory_true"] = downsample_spatial_field(sample["trajectory_true"].float(), args.ny, args.nx, args.nz)

    data_cfg = dict(sample.get("data_cfg", {}))
    data_cfg["source_shape"] = source_shape
    data_cfg["ny"] = int(args.ny)
    data_cfg["nx"] = int(args.nx)
    data_cfg["nz"] = int(args.nz)
    data_cfg["downsample_alignment"] = "cheb_y_interp_even_xz"
    sample["data_cfg"] = data_cfg

    if isinstance(payload, dict) and "sample" in payload:
        out = dict(payload)
        out["sample"] = sample
    else:
        out = sample
    torch.save(out, output_path)

    print(f"saved: {output_path}")
    print(f"u0 shape: {tuple(sample['u0'].shape)}")
    print(f"trajectory_true shape: {tuple(sample['trajectory_true'].shape)}")
    print(f"max_modes: {data_cfg.get('max_mode_x')}, {data_cfg.get('max_mode_y')}, {data_cfg.get('max_mode_z')}")


if __name__ == "__main__":
    main()
