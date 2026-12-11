# Finite-Horizon Detection Reproducibility Code

This repository contains focused code, configuration, and aggregate data for reproducing computational experiments on finite-horizon information delivery and resilient binary detection. It is a code-and-data release candidate, not a manuscript archive. The central WPEF implementation is included; keep this package private until the authors approve public disclosure and select a software license.

## Requirements and quick start

Use Python 3.11.5 with the pinned dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
make test
make verify-action-counts
make plot-two-hop
make plot-small-rings
```

Vector plots are written locally under `outputs/figures/`; they are excluded from version control and from the release ZIP. The plotting commands read only the included data files and do not run an optimizer.

## Components

| Component | Entry point | Released data |
|---|---|---|
| Finite-support two-hop risk and information-class comparisons | `scripts/reproduce_two_hop_exact.py` | `data/two_hop/exact_information_risks.csv`, `reliability_orders.csv` |
| Exhaustive Majority / Drop-one / WPEF comparison | `scripts/reproduce_two_hop_ablation.py` | `data/two_hop/ablation_risks.csv` |
| Small-ring deterministic minimax MILP | `scripts/solve_small_ring_grid.py` | `data/small_rings/minimax_grid.csv`, `full_grid_intervals.csv` |
| Conditional-risk certificate aggregates | `scripts/reproduce_conditional_certificate.py` | `data/conditional_certificate/` |
| Candidate-pool Monte Carlo protocol | `scripts/reproduce_larger_rings.py` | `data/larger_rings/` |
| Plotting from released results | `scripts/plot_two_hop.py`, `scripts/plot_small_ring_results.py` | two-hop and small-ring CSV files |

`PAPER_TO_CODE_MAP.md` maps each result item to its script and command. `DATA_DICTIONARY.md` describes every public CSV and JSON file.

## What the computations do

- **Finite-support calculations:** the two-hop ablation enumerates finite sensor outcomes and legal attack actions using rational arithmetic. The information-class risk calculation solves finite-support linear programs numerically over the released configuration grid.
- **MILP optimization:** the small-ring program constructs deterministic decision rules and computes solver bounds. The included 216-row data are archived results; reproducing all cells requires running the solver command and can take substantially longer than plotting.
- **Monte Carlo:** the larger-ring program uses recorded candidate pools, NumPy `default_rng` seeds, a 2,000-episode selection stage, and a separate 20,000-episode evaluation stage. Integer error counts are included for the action evaluations and selected attacks.
- **Plotting:** scripts regenerate vector figures from released CSV data. They do not recalculate the underlying risks or rerun the MILP.

## Commands

Fast checks and plots:

```bash
make test
make verify-action-counts
make plot-two-hop
make plot-small-rings
make plot-full-grid
```

Exact and simulation runs:

```bash
make reproduce-two-hop
make reproduce-two-hop-ablation
make reproduce-conditional-certificate
make reproduce-large-rings
make verify-reproduction
```

Longer solver run:

```bash
make solve-small-ring-grid
make reproduce-all
```

The individual exact/simulation commands write recomputed tables under `outputs/`. `make verify-reproduction` compares those outputs with the released values and is intended to be run after the two-hop, ablation, certificate, and larger-ring commands. `make reproduce-all` also invokes the 216-configuration solver. The full solver run can take hours depending on hardware and solver behavior; no runtime guarantee is made.

## Validation status for this package build

In the environment recorded in `ENVIRONMENT.md`, exact two-hop results, the 12-row ablation, the conditional-certificate aggregates, and all selected and common-pool larger-ring aggregate counts were rerun and compared with the included data. The comparison tolerances and row counts are recorded in the internal packaging report, not embedded as additional data claims here.

The Python module commands behind the Makefile recipes were exercised directly. GNU Make was not installed in the packaging environment, so the `make ...` wrapper commands themselves were not invoked here. The full small-ring MILP rerun and `make reproduce-all` were not run for this package build.

Observed wall times on the recorded Windows/Python environment were approximately 7 seconds for the 325-point finite-support LP run, 16 seconds for the full saved selected/common-pool Monte Carlo run, and 5 seconds for generating all four vector-plot files. The unit tests completed in under one second. The ablation and certificate runners were exercised and compared, but separate wall times were not retained. The full 216-cell MILP was not run; its configured per-call limit is 60 seconds and the total duration can be hours.

The 216-row small-ring result set is included with its stored feasible bounds, solver states, interval bounds, and gap-certification fields. The full MILP grid was not rerun for this packaging task. Some archived cells are unresolved or have solver statuses other than `optimal`; inspect those status and interval fields directly. `full_grid_intervals.csv` also records local recheck status rather than treating missing rechecks as resolved. The figures preserve interval-spanning markers and do not replace unresolved intervals with point estimates.

The numeric Hoeffding half-widths in the larger-ring files are retained as archived values. This package does not state a family-wise or simultaneous confidence guarantee. No episode-level traces are included.

## Solver and licensing

The MILP uses `scipy.optimize.milp` with the HiGHS backend bundled through SciPy. The recorded environment reported HiGHS 1.2.2. No proprietary solver binary or license file is included. A separate software license has not yet been selected; the package is therefore a local release candidate and is not presently licensed for broad reuse.

## Data and limitations

Inputs and outputs are CSV and JSON. Rational-valued solver endpoints are preserved as strings where present; Monte Carlo records include integer errors, episode counts, and seeds. See the data dictionary for row-level semantics and provenance. The exact package boundary excludes manuscript files, supplementary documents, internal proof assets, and paper figure composites.

## Citation

Complete this section with the approved citation and persistent archive identifier after publication and author approval. No manuscript or source link is bundled here.
