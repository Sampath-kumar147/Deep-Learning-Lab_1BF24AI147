# Lab 4 output

[Model checks](smoke_checks.csv): all three model architectures passed output shape, right-padding invariance and padding-gradient checks in a local CPU test of the same model logic. These are not AG News training results. AG News could not be downloaded in the execution environment, so classification accuracy, confusion matrices and gating ablation remain unmeasured.

To generate those results from the repository root: `python -m lab4.code.run` (after installing `lab4/other/requirements.txt`).
