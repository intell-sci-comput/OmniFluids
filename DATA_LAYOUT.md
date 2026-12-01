# Required data layouts

Datasets and pretrained checkpoints are **not bundled**. Published KSE,
2D NSE, 3D NSE and channel-flow data are available from
[Zenodo](https://doi.org/10.5281/zenodo.24710635); use the file index and
README in that record to select the relevant archive. The original cylinder-
wake PIV data are available from
[Code Ocean](https://doi.org/10.24433/CO.6670426.v2). Data-PT pre-training
shards and forcing-amplitude sweep data are not included in the Zenodo data
record. The data record describes the precise published scope.

Pretrained checkpoints are not publicly distributed. Run the training stages
to obtain your own weights. The data generators produce new synthetic
trajectories; generation alone is not a claim of exact paper reproduction.
Only load PyTorch/pickle files from sources you trust.

## Periodic benchmarks

Each data root has `dataset/` and `log/`. The configuration JSON is stored as
`log/cfg_<name>.txt`. It records grid size, downsampling, forecast horizon,
stored-frame rate and parameter range.

| System | Fields | Parameters | Stored tensor layout |
|---|---|---|---|
| KSE | `dataset/train_1_1`, `val_1_1`, `test_1_1` | `param_train_1_1`, etc. | trajectory, x, y, time |
| 2D NSE | `dataset/data_train4000`, `data_val4000`, `data_test4000` | `f_train4000`, etc. | trajectory, x, y, time |
| 3D NSE | `dataset/data_train_3000`, `data_val_3000`, `data_test_3000` | `visc_train_3000`, etc. | trajectory, x, y, z, time, component |

KSE parameter tensors contain alpha and beta. 2D NSE parameter tensors contain
the forcing field and a spatially repeated log10 viscosity, in that order.
3D NSE viscosity tensors contain log10 viscosity. The reference includes the
initial frame; periodic-student evaluation excludes it from rollout means.

The 2D data CLI accepts only step/frame combinations that the retained solver
can record without a partial or duplicated output interval. The 3D solver
subdivides each output interval, with `--dt` as an upper bound. Synthetic
generation is not a substitute for documenting the original reference files
when making an exact figure-reproduction claim.

## Channel flow

See the channel README for payload keys, the wall-normal/x/z array order,
grid downsampling and the selected train/validation/test split. Config JSON
files refer to relative sample locations. Populate those locations, or pass
explicit `--train_sample_paths`, `--val_sample_path` and `--test_sample_path`.

## Assets outside this release

The manuscript's Source Data spreadsheets, experimental PIV files and final
figure artwork are separate publication assets. This code release does not
relicense third-party experimental data or include them in the MIT grant.
