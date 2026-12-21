# OmniFluids

Code accompanying **Modeling Fluid Dynamics with Physics Pre-trained Operator
Learning**, by Rui Zhang, Qi Meng, Han Wan, Mengtao Yan, Zeyu Li, Wang Han,
Yang Liu, Zhi-Ming Ma and Hao Sun.

OmniFluids combines physics-only pre-training across flow conditions, operator
distillation and adaptation using a small number of target trajectories.

**Version:** `1.0.0` (2 December 2026).

Software archive: [doi:10.5281/zenodo.24724734](https://doi.org/10.5281/zenodo.24724734).
This release contains source code and documentation. Pretrained checkpoints
are not distributed. Datasets are available separately at
[Zenodo](https://doi.org/10.5281/zenodo.24710635).

## Contents

| Directory | System | Included stages |
|---|---|---|
| `kse2d/` | 2D Kuramoto–Sivashinsky equation | Data, physics pre-training, distillation, fine-tuning |
| `nse2d/` | Periodic 2D Navier–Stokes equation | Same four stages |
| `nse3d/` | Periodic 3D Navier–Stokes equation | Same four stages |
| `channel3d/` | Wall-bounded channel flow | Same four stages and data downsampling |
| `evaluate_periodic.py` | Periodic student evaluation | Per-trajectory/time relative L2 and correlation |
| `tests/` | Small CPU checks | CLI, model, data generation and RK4 convergence |

This release covers the four core solver/model pipelines. It does not yet
include the separate Data-PT comparison, every baseline, the inverse/control/
PIV examples, or the final figure-assembly scripts. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the tested scope and remaining work.

## Environment

Verified research environment: Linux, Python **3.10.14**, PyTorch
**2.5.1+cu124**, CUDA runtime **12.4**, NumPy **1.26.4**, SciPy **1.15.3**,
Matplotlib **3.9.2**, einops **0.8.0** and THOP **0.1.1.post2209072238**.
GPU experiments use NVIDIA A800 80 GB; the reduced smoke tests run on CPU.
Full-resolution training needs substantially more memory than the smoke tests.

For the CUDA 12.4 environment:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Do not upgrade dependencies while reproducing an archived configuration.
Training examples below assume Linux/bash and an activated environment.

## Quick check without datasets or checkpoints

From the repository root:

```bash
python tests/smoke_2d.py .
python tests/smoke_3d.py . --device cpu
```

Expected final messages: `ALL 2D CHECKS PASSED` and `ALL CHECKS PASSED`.
Tests use temporary directories and small grids; they are functional checks,
not a reproduction of paper-level accuracy or computational cost.

## 2D NSE example

Run each command in the indicated stage directory. Use a new dataset name or
output directory for each experiment. Existing data names are not overwritten.

```bash
cd nse2d/data
python main.py --device cuda:0 --re '[500,2500]' --name test_multi --seed 1 --N 10
python main.py --device cuda:0 --re '[4000,4000]' --name train4000 --seed 0 --N 10
python main.py --device cuda:0 --re '[4000,4000]' --name val4000 --seed 2 --N 2
python main.py --device cuda:0 --re '[4000,4000]' --name test4000 --seed 1 --N 10
cd ../pretrain
python main.py --device cuda:0 --data_path ../data --data_name _multi
cd ../distillation
python main.py --device cuda:0 --data_path ../data --data_name _multi \
  --model_path ../pretrain/model/<teacher-checkpoint>.pt
cd ../finetune
python main.py --device cuda:0 --data_path ../data --data_name 4000 \
  --model_path ../distillation/model/<student-checkpoint>.pt \
  --num_iterations 1000 --lr 0.00005
```

Replace `<teacher-checkpoint>` and `<student-checkpoint>` with files generated
in the preceding stages. Keep the generated filenames: the legacy 2D training
entrypoints parse architecture settings from them. Checkpoint loading is strict.
Repeat the three target-data commands with `2000` for the ID setting.

The teacher uses a 256-square grid and 50 outputs per 0.2 time unit; the student
uses a 128-square grid and a 1.0-unit rollout interval. Five teacher calls form
each distilled target. Fine-tuning uses 1,000 updates, with validation selecting
the saved checkpoint. Test trajectories are separate from training/validation.

## KSE example

From `kse2d/data`, generate the diagnostic set and the chosen target regime:

```bash
python main.py --mode test --param1 '[0.1,0.5]' --param2 '[0.1,0.5]' --name test_multi
python main.py --mode train --param1 '[1,1]' --param2 '[1,1]'
python main.py --mode val --param1 '[1,1]' --param2 '[1,1]'
python main.py --mode test --param1 '[1,1]' --param2 '[1,1]'
cd ../pretrain
python main.py --device cuda:0 --data_path ../data --data_name multi
cd ../distillation
python main.py --device cuda:0 --data_path ../data --data_name multi \
  --model_path ../pretrain/model/<teacher-checkpoint>.pt
cd ../finetune
python main.py --device cuda:0 --data_path ../data --data_name _1_1 \
  --model_path ../distillation/model/<student-checkpoint>.pt \
  --num_iterations 1000 --lr 0.0002
```

For the ID regime use parameter pairs `[0.2,0.2]`, `[0.5,0.5]` and suffix
`_0.2_0.5`. The teacher/student grids are 64-square/32-square. Dataset counts
default to 2 training, 2 validation and 10 test trajectories. `--N` and
`--seed` explicitly override these defaults.

## Periodic 3D NSE and channel flow

See [nse3d/README.md](nse3d/README.md) and
[channel3d/README.md](channel3d/README.md) for the complete commands.

- 3D teacher: 25 outputs over 0.5 time unit; **two** teacher calls form a
  1.0-unit student target. Periodic 3D fine-tuning defaults to 1,000 updates.
- Channel: 0.1-unit teacher and 0.5-unit student intervals; **five** teacher
  calls per target. Its selected adaptation protocol uses 3,000 updates and
  the t=4–8 window, distinct from the periodic benchmarks.

## Evaluate a periodic student

Example from the repository root, using locally generated files:

```bash
python evaluate_periodic.py --benchmark nse2d \
  --checkpoint nse2d/finetune/model/<student-checkpoint>.pt \
  --data_root nse2d/data --data_name 4000 \
  --device cuda:0 --output evaluation/nse2d_re4000.json
```

KSE uses `--benchmark kse2d --data_name _1_1`; 3D NSE uses
`--benchmark nse3d --data_name _3000` with the corresponding data root.
The evaluator uses all supplied test trajectories, reports non-initial
forecast times, and refuses an existing output path. This evaluation uses
the supplied reference tensors and model-grid subsampling; it is not the
separate accuracy-qualified numerical-resolution sweep.

## Data, licensing and citation

[DATA_LAYOUT.md](DATA_LAYOUT.md) lists file layouts and data requirements.
Large assets are not silently downloaded or created by installation.

Original contributions are MIT-licensed. Third-party Apache-2.0 and MIT terms
are retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`.

The associated preprint is [arXiv:2506.10862](https://arxiv.org/abs/2506.10862).
Cite the version-specific software DOI above when using this code.
The software authors, version, release date and DOI are in `CITATION.cff`.
