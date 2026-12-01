# Wall-bounded channel flow

The four stages use the same directory layout as the periodic benchmarks.
`pretrain/config.json`, `distillation/config.json`, and `finetune/config.json`
provide the selected experiment's defaults; command-line arguments override
them. Python 3.10 and the repository-level requirements are sufficient.

The domain is periodic in x and z, with periods 2π and π. The wall-normal y
coordinate uses a Chebyshev grid and no-slip walls. Array order is
`(trajectory, y, x, z, time, component)`. The data solver and initial-condition
sampler are included locally; no files outside this repository are imported.

## Data

Run from `channel3d/data`, for example:

```bash
python main.py --device cuda:0 --ny 256 --nx 256 --nz 128 \
  --re '[4000,4000]' --ubulk '[0.36,0.36]' --pressure_grad 0.05 \
  --T 8 --dt 0.0005 --record_steps 16 --N 1 --seed 0 --name trajectory00
python downsample_sample_payload.py --input dataset/sample_trajectory00.pt \
  --output dataset_128/sample_trajectory00.pt --ny 128 --nx 128 --nz 64
```

The saved payload contains `trajectory_true`, `time_points`, `u0`, `uT`,
`param`, and `data_cfg`. Model parameters are `(nu, bulk velocity, pressure
gradient)`, with viscosity in physical units. Use unique output names.
`downsample_time_grid.py` coarsens stored observation times.

The final experiment uses existing ten-trajectory data, with training indices
`0,1,2,5,6,7,8,9`, validation index `4`, and test index `3`. The included
`rebuild_re4000_t8_dt05_split_test03_val04.py` reconstructs this split from the
original eight-training/two-test payloads placed under its `OLD_DIR`.
Its expected filenames and output directory are declared at the top of the
script. The final learning/evaluation grid is 128×128×64, with stored frames
spaced by 0.5. For existing data, pass explicit sample paths or populate the
relative dataset locations listed in each stage's configuration.

## Physics-only pretraining

Run from `channel3d/pretrain`:

```bash
python main.py --device cuda:0 --device_test cuda:0
```

The default teacher has width 32, 4 layers, 64 modes, and 40 internal output
slices per 0.1-unit interval. Training samples span Re=2000–4000 and bulk
velocity 0.28–0.36. Named evaluation samples, including the Re=3000 selection
case, are configured in `config.json`. They must be supplied before running
the default experiment. `--extra_eval_cases_json '{}'` disables named cases
when explicit `--val_sample_path` and `--test_sample_path` are supplied.

## Distillation

Run from `channel3d/distillation`:

```bash
python main.py --device cuda:0 --device_test cuda:0 \
  --teacher_ckpt ../pretrain/model/<teacher-checkpoint>.pt \
  --val_sample_path <validation-sample>.pt --test_sample_path <test-sample>.pt
```

The selected student uses a factorized Fourier/U-Net architecture with width
52, 6 layers, 48 modes, and a 48-channel U-Net branch. Five 0.1-unit teacher
steps supervise one 0.5-unit student step. Defaults retain the 10,000-iteration
distillation budget and the original learning-rate schedule.

## Fine-tuning

Run from `channel3d/finetune`:

```bash
python main.py --device cuda:0 --device_test cuda:0 \
  --teacher_ckpt ../pretrain/model/<teacher-checkpoint>.pt \
  --init_student_ckpt ../distillation/model/<student-checkpoint>.pt \
  --train_sample_paths <training-sample>.pt \
  --val_sample_path <validation-sample>.pt --test_sample_path <test-sample>.pt
```

Defaults use the selected Re=4000 experiment: 3,000 iterations, learning rate
0.0005, training/evaluation window t=4–8, and rollout interval 0.5. The
component-wise delta-normalized loss and rollout curriculum are retained.
Each stage writes timestamped logs/configurations and checkpoints under its
own `log` and `model` directories. Original data, weights, results, and plotting
assets are not included or modified.
