# Periodic 3D Navier–Stokes

Use Python 3.10 and the dependencies in the repository-level `requirements.txt`.
The solver uses a periodic domain of side length 2π, rotational-form nonlinear
advection, spectral pressure projection, and linear forcing `0.1 u`.

## Data

Run from `nse3d/data`:

```bash
python main.py --device cuda:0 --re '[500,2500]' --name test_multi --seed 1
python main.py --device cuda:0 --re '[3000,3000]' --name train_3000 --seed 0 --N 4
python main.py --device cuda:0 --re '[3000,3000]' --name val_3000 --seed 2 --N 2
python main.py --device cuda:0 --re '[3000,3000]' --name test_3000 --seed 1 --N 4
```

Defaults: numerical grid 512³, stored grid 128³, horizon 10, maximum internal
step 0.001, and 10 stored frames per unit time. `--dt` is an upper bound on
the RK4 step; each output interval is subdivided into equal steps no larger
than this bound. Saved times are exactly `j*T/record_steps`, including a
separate initial frame at zero. Use `--output_dir` to select another data root.
An existing dataset name is not overwritten.

Files are `dataset/data_<name>`, `dataset/visc_<name>`,
`dataset/time_<name>`, and `log/cfg_<name>.txt`. Velocity tensor layout is
`(trajectory, x, y, z, time, component)`; viscosity files store `log10(nu)`.
The Reynolds-number parameter is `Re=1/nu`.

## Pretraining

Run from `nse3d/pretrain`:

```bash
python main.py --device cuda:0 --data_path ../data --data_name _multi
```

The teacher uses width 40, 6 layers, 64 Fourier modes, 8 experts, and 25 output
slices per 0.5-unit prediction interval. Initial fields and parameters are
sampled for physics-only optimization. The `test_multi` files provide
evaluation data, not supervised pretraining targets.

## Distillation

Run from `nse3d/distillation`:

```bash
python main.py --device cuda:0 --teacher_checkpoint ../pretrain/model/<checkpoint>.pt
```

The student defaults to width 80, 6 layers, 32 modes, and 8 experts on 128³.
Two teacher inference steps provide each 1-unit student target. Each sampled
teacher target is reused for ten student optimizer updates, as in the research
implementation. Set `--teacher_modes`, `--teacher_width`, `--teacher_n_layers`,
and `--input_dim` when using another teacher architecture.

## Fine-tuning

Run from `nse3d/finetune`:

```bash
python main.py --device cuda:0 --model_path ../distillation/model/<checkpoint>.pt \
  --data_path ../data --data_name _3000 --num_train 4 --num_iterations 1000
```

Use matching `--modes`, `--width`, `--n_layers`, and `--K` for the supplied
checkpoint. Checkpoint loading is strict. Validation error selects the saved
model. New models and logs receive timestamped names in the current stage's
`model` and `log` directories. No pretrained weights or reference trajectories
are bundled here.

For a small solver test, run `python -m unittest test_nse.py` from `nse3d/data`.
