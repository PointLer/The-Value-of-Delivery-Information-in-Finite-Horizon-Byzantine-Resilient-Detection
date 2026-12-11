# Data Dictionary

CSV files use one header row. Unless stated otherwise, risk values are probabilities in [0,1]; columns ending in `_pp` are percentage points. Stored exact-rational endpoints remain text such as `279/400` to avoid precision loss. Monte Carlo error counts are integers; estimated risks are count divided by episode count.

## Configuration files

| File | Contents |
|---|---|
| `configs/two_hop.json` | Two-hop graph, sensor accuracy, deadline, attack budget, WPEF grouping, and 440-action validation case. |
| `configs/small_ring_grid.json` | The 216 structural/accuracy configurations, common nominal-risk budget, information classes, and solver tolerances. |
| `configs/conditional_certificate.json` | Conditional-risk graph, deadline, attack budget, WPEF erasure rule, and fixed groups. |
| `configs/larger_ring_monte_carlo.json` | Monte Carlo episode counts, RNG API, pool/seed file references, and tie rules. |

## `data/action_count_checks.json`

Stores expected nonempty action counts, the single clean action, and policy count. Values are independently enumerated by `make verify-action-counts` and tested by `make test`.

## Two-hop data

| File | One row/object represents | Value type and source |
|---|---|---|
| `data/two_hop/exact_information_risks.csv` | One sensing-accuracy grid point for the fixed two-hop configuration; includes ID/Full, Time, and Count risks and LP metadata. | Finite-support LP values; reproduced by `scripts/reproduce_two_hop_exact.py` using `configs/two_hop.json`. There are 325 rows. |
| `data/two_hop/reliability_orders.csv` | One attack budget for the plotted `q=5` graph. | Integer reliability orders; derived deterministic values. |
| `data/two_hop/ablation_risks.csv` | One graph/accuracy/detector triple, with worst-case risk, tied risk, multi-abnormal probability, action count, worst action, and a stored reference value. | Exact finite sensor and action enumeration; 12 rows. `scripts/reproduce_two_hop_ablation.py` independently recomputes the risks and action witnesses. |

## Small-ring data

| File | One row represents | Value type and source |
|---|---|---|
| `data/small_rings/minimax_grid.csv` | One `(n,a,m,T,p)` configuration with Count and ID deterministic minimax lower/upper bounds, solver status, nominal risk, gap interval, and certification fields. | Archived solver/analytic bounds; includes rational strings where available. There are 216 unique configurations. `configs/small_ring_grid.json` defines the grid and `scripts/solve_small_ring_grid.py` regenerates solver output. |
| `data/small_rings/full_grid_intervals.csv` | One of the same 216 configurations with Count and Identity gap intervals, certified-bin labels, marker state, source category, and local recheck state. | Derived interval/plot data; `local_recheck_status` is preserved as recorded, including `not_run`. Used by the full-grid plot. |
| `data/small_rings/main_figure_intervals.csv` | One `n=10` structural configuration and accuracy point for `T=1,2,3`. | Derived 108-row plot data. The plotted `T=2,3` panels use 72 rows; the 36 `T=1` rows are retained in the data file. |
| `data/small_rings/feasible_baseline.csv` | One feasible deterministic rule/risk baseline for a configuration. | Archived feasible upper-bound input used by the MILP script; not a new optimum claim. |

The stored solver status and interval columns govern interpretation. An unresolved or non-optimal status is not a zero gap and should not be converted to a point value. Plot markers indicate intervals that span multiple bins.

## Conditional-certificate data

| File | One row represents | Value type and source |
|---|---|---|
| `data/conditional_certificate/certificate_pairs.csv` | One positive-probability attack/erasure-event pair, with event probability, joint error probability, conditional risk, certificate, and slack. | Exhaustive finite enumeration with floating-point probability arithmetic; 452 rows, split 220/86/146 for `r=0,1,2`. |
| `data/conditional_certificate/event_envelopes.csv` | One erasure-event class with its parameters and upper envelope. | Derived exact/finite risk summary from `scripts/reproduce_conditional_certificate.py`. |
| `data/conditional_certificate/table_aggregates.csv` | One displayed aggregate group keyed by erasure size and event-set class. | Derived from unrounded pair data; six rows. Gap is in percentage points. |

The pair-count totals are included as checks and are generated from the enumeration, not inserted as row data by the script.

## Larger-ring data

| File | One row/object represents | Value type and source |
|---|---|---|
| `data/larger_rings/candidate_pools.json` | Candidate placement pool and per-configuration random seeds. | Machine-readable placements and the saved pool-generation seed. |
| `data/larger_rings/run_manifest.json` | One Monte Carlo configuration, with selection/evaluation seeds, episode counts, candidate pools, detector rules, and common-pool definitions. | Saved run manifest; used by `scripts/reproduce_larger_rings.py`. |
| `data/larger_rings/selection_action_counts.csv` | One action tested during selection for one `(n,a,m,T,p)` configuration. | Integer errors over 2,000 episodes for each detector; includes action, candidate pool, seed, and tie counts. |
| `data/larger_rings/selected_evaluation.csv` | One detector's selected attack and its fresh evaluation. | Integer errors over 20,000 fresh episodes, estimated risk, archived numeric half-width, both seeds, selected action, and tie/erasure rules. There are 72 rows. |
| `data/larger_rings/common_pool_action_counts.csv` | One action evaluated on the saved common attack pool. | Integer errors over the recorded 20,000-episode batch; 984 rows. |
| `data/larger_rings/common_pool_summary.csv` | One common-pool network/deadline configuration. | Aggregate maximum empirical rates and archived interval endpoints; 12 rows. `reported_hoeffding_half_width` preserves the numeric width without asserting a family-wise guarantee. |
| `data/larger_rings/nominal_checks.csv` | One nominal-risk validation configuration. | Stored numerical checks for the corresponding graph and sensor settings. |

## Integrity manifest

`data/SHA256SUMS.json` records SHA-256 hashes for the public data files other than the manifest itself. Regenerate it with `python scripts/build_data_manifest.py` after any approved data change.
