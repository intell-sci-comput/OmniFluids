# OmniFluids 1.0.0

Released 2 December 2026. Software archive:
https://doi.org/10.5281/zenodo.24724734.

This release adds periodic 3D Navier-Stokes and channel-flow pipelines to the
public repository alongside the updated 2D KSE and 2D NSE pipelines. It is
based on the author-reviewed 1.0.0-rc1 package and includes the public dataset
link, software citation metadata and retained third-party licenses.

Changes relative to the audited source copy:

- Added installation, data-layout, scope, testing, licensing and citation files.
- Pinned dependency versions to the verified research environment.
- 2D stage entrypoints now honor `--data_name` and `--file_name`, use normalized
  data paths, require checkpoint paths, and load checkpoint state strictly.
- Timestamped 2D log/model names now include the year and microseconds.
- Periodic 2D NSE fine-tuning defaults to 1,000 optimizer updates. KSE and
  periodic 3D NSE also use 1,000; channel flow retains its separate 3,000-update
  protocol.
- KSE student architecture defaults now match its 32-square checkpoint shape.
- KSE fine-tuning learning rate is 0.0002, matching the checked selected-run log.
- 2D data CLI runs one requested dataset, parses parameter pairs as JSON,
  honors trajectory counts and seeds, checks frame/step divisibility, and
  refuses existing output names. Remainder batches are no longer discarded.
- 3D test evaluation no longer silently truncates the supplied test set to two
  trajectories; the separate validation-set handling is unchanged.
- Added periodic-student metric evaluation and temporary-data smoke tests.

Neural-network definitions and physics losses were not changed during release
preparation. The previously corrected 3D RK4 implementation is retained and
tested for fourth-order convergence. Regenerating numerical trajectories with
a corrected solver is not a claim of bitwise identity with historical files.

This is not a new full training run or a validation of every paper figure.
The separate Data-PT comparison, every baseline, inverse/control/PIV examples
and final figure-assembly scripts are outside this release. Checkpoints are
not distributed. Data access and verification limits are documented in
DATA_LAYOUT.md and REPRODUCIBILITY.md.
