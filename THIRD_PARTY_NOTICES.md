# Third-party notices

The root MIT license applies to original OmniFluids contributions, not as a
replacement for third-party terms. Keep this file and the license texts when
redistributing the package.

## Physics-informed neural operator / 2D NSE solver

The periodic 2D NSE discretization in `nse2d/data/nse.py` is adapted from
[neuraloperator/physics_informed](https://github.com/neuraloperator/physics_informed),
as identified in the manuscript. It retains **Apache-2.0** terms; the full
upstream license is in `licenses/physics_informed-APACHE-2.0.txt`.
The local implementation changes the domain/parameter and data-generation
interfaces. The release-candidate CLI/batching changes do not replace the
integrator. This package's MIT license does not remove Apache attribution,
notice or patent terms from the adapted component.

## Factorized Fourier layers

The factorized spectral/backcast/feed-forward implementation family in the
benchmark `model.py` files follows
[alasdairtran/fourierflow](https://github.com/alasdairtran/fourierflow).
Preserve its MIT attribution: **Copyright (c) 2021 Alasdair Tran**.
See `licenses/fourierflow-MIT.txt`. OmniFluids adds parameter-conditioned
operator mixing, its teacher/student output structures, and benchmark-specific
architectures. This is not a redistribution of the full fourierflow repository.

## 3D spectral solver reference

The manuscript identifies the Navier–Stokes example of
[jipolanco/PencilFFTs.jl](https://github.com/jipolanco/PencilFFTs.jl) as a source
for the 3D solver. Its MIT attribution is **Copyright (c) 2019 Juan Ignacio
Polanco**; see `licenses/PencilFFTs-MIT.txt`. The packaged solver is the
PyTorch implementation, not the Julia package.

## Runtime dependencies (not vendored)

Dependencies are installed separately and retain their own terms. The audited
environment uses PyTorch 2.5.1 (BSD-3-Clause), NumPy 1.26.4 and SciPy 1.15.3
(BSD-family with bundled-library notices), Matplotlib 3.9.2 (its project
license), einops 0.8.0 (MIT), and the **Lyken17** THOP build
`0.1.1.post2209072238` (MIT). Do not substitute a different THOP distribution
and assume its license is identical. CUDA is supplied separately under
NVIDIA's terms.

Upstream license texts were checked on 1 December 2026. A future addition of
baseline code, images, experimental data, or model weights needs its own
provenance and license review. No third-party photographs or manuscript figures
are included in this code archive.
