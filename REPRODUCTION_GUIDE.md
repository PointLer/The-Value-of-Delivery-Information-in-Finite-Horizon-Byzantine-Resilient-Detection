# Reproduction Guide

Run commands from the repository root after installing `requirements.txt`.

## Fast validation and plots

```bash
make test
make verify-action-counts
make plot-two-hop
make plot-small-rings
make plot-full-grid
```

Tests and action-count verification use only the standard library plus NumPy/SciPy dependencies. Plot commands read included CSV files and write vector PDF/SVG files under `outputs/figures/`; those generated image files are intentionally ignored and are not part of this package archive.

## Recompute numerical results

```bash
make reproduce-two-hop
make reproduce-two-hop-ablation
make reproduce-conditional-certificate
make reproduce-large-rings
make verify-reproduction
```

The first command evaluates the 325 stored parameter points using finite-support risk calculations and numerical LP optimization. The ablation command exhaustively evaluates 169 or 289 actions for the two graph sizes, including one clean action. The certificate command enumerates admissible attacks and deadline-erasure events using floating-point probability arithmetic. The larger-ring command reruns the recorded selection and evaluation pools and also recomputes the 12 common-pool summaries. `make verify-reproduction` compares row keys and aggregate values against the included released tables; it requires the preceding recomputation outputs to exist.

## Small-ring solver recomputation

```bash
make solve-small-ring-grid
```

This calls the SciPy/HiGHS MILP implementation over the configured small-ring cases. It writes recomputed output, rule, and scratch files only below ignored `outputs/`. It may be long-running; the saved 216-row interval tables are provided so that plotting and interval inspection do not require this solver run. A non-optimal or unresolved status must be interpreted from the status, bound, and gap columns rather than converted into a point estimate.

## Combined run

```bash
make reproduce-all
```

The combined target runs the exact enumerations, conditional certificate, larger-ring Monte Carlo, the full small-ring MILP grid, and then the aggregate comparisons. It can take substantially longer than the fast plotting and validation commands.

For this candidate build, the underlying Python module commands were tested directly; GNU Make was unavailable, so Makefile recipes themselves have not been invoked in this environment. The full 216-cell MILP and the combined target remain unrun here.

## Reproduction levels

| Level | What is regenerated | Solver needed? | Status in this package build |
|---|---|---:|---|
| Plot from stored results | Vector Figure 2/3/4/Supplementary Figure 5 data views | No | Scripts included; PDF previews checked outside the public package |
| Exact two-hop calculation | 325 finite-support LP rows | SciPy LP | Rerun and compared |
| Two-hop ablation | 12 worst-case detector-risk rows | No optimization solver | Rerun and compared |
| Conditional certificate | Attack/event pair and aggregate tables | No optimization solver | Rerun and compared |
| Larger-ring simulation | Selection/evaluation action counts and common-pool summaries | No optimization solver | Rerun and compared using saved seeds and pools |
| Small-ring grid | 216 deterministic minimax cells | SciPy/HiGHS MILP | Archived bounds included; full grid not rerun for package validation |

The public CSV data are the reference inputs for plots. Recomputed artifacts stay in ignored `outputs/` and are not added to the release ZIP.
