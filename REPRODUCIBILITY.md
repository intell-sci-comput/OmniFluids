# Verification scope

This file distinguishes functional verification from full experimental
reproduction. No full pre-training or fine-tuning run was performed while
preparing this release.

## Verified on 1 December 2026

- All Python source files passed syntax parsing.
- All 16 benchmark/stage CLI help commands completed successfully.
- Reduced models for all 12 benchmark/training-stage combinations completed
  a forward pass, backward pass and optimizer update on CPU.
- Tiny data-generation runs completed for all four systems with finite output.
- 2D remainder batches were checked at 101 KSE and 21 NSE trajectories;
  attempting to reuse an output name was rejected.
- 3D RK4 step-halving error ratios were about 16–17 for linear and nonlinear
  tests, consistent with fourth order. The tested spectral-divergence ratio
  was 5.6e-16; requested output times were preserved.
- Seven author-held core-model checkpoints loaded strictly: two KSE students,
  two 2D NSE students, one 3D teacher, one 3D student and the selected channel
  student. They are not distributed. Strict loading verifies architecture
  compatibility; by itself it does not reproduce a prediction/error curve.
- The new periodic evaluator was also run with the author-held OOD KSE and
  2D NSE checkpoints and reference tensors (10 test trajectories each).
  Rollout-mean relative L2 errors were 0.04003573 and 0.13947809, respectively.
  The 3D evaluation path has not been run end-to-end in the candidate audit.

## Preserved implementation details

The periodic teacher loops include iteration zero (`range(num_iterations+1)`).
Distillation additionally performs ten student optimizer updates per sampled
teacher batch. A setting of 2,000 outer iterations therefore corresponds to
20,010 student updates in these retained loops, not 2,000 updates. This
release does not silently change that training schedule.

The model architecture, losses, numerical discretizations and benchmark
normalizations were not replaced to obtain a different accuracy result.
The corrected 3D RK4 solver is retained from the audited source tree.

## Work still needed before calling this a complete paper-reproduction archive

1. Package the separate Data-PT pre-training/controlled fine-tuning programs,
   baseline implementations, downstream-task examples and plotting workflows.
2. Use the public data record at https://doi.org/10.5281/zenodo.24710635
   and its file index for the shared reference data. The original PIV record
   is https://doi.org/10.24433/CO.6670426.v2. Checkpoints are not publicly
   distributed. See DATA_LAYOUT.md for the published data scope.
3. Validate complete training/evaluation workflows on the final selected
   inputs; functional smoke tests are not a guarantee of identical metrics,
   runtimes or convergence after retraining.

## Release provenance

Version 1.0.0 is based on the author-reviewed 1.0.0-rc1 candidate. The
release preparation preserves the candidate Python implementations and
configuration files. Software archive: https://doi.org/10.5281/zenodo.24724734.

The existing 2D and 3D smoke suites were rerun successfully on 2 December
2026 in an isolated directory using the research Python environment. These
checks cover 16 CLI entrypoints, 12 reduced model-stage forward/backward/
optimizer checks, tiny data generation, remainder handling and 3D RK4
convergence. Text-file line endings and trailing whitespace were normalized;
Python abstract syntax trees were checked against the reviewed candidate.
