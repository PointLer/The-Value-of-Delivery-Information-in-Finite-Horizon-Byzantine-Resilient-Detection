# Paper-to-Code Map

This index refers to result item numbers only; no manuscript text or figure artwork is included.

| Paper item | Code entry point | Public data | Reproduction command |
|---|---|---|---|
| Figure 2 | `scripts/plot_two_hop.py`, `scripts/reproduce_two_hop_exact.py` | `data/two_hop/exact_information_risks.csv`, `reliability_orders.csv` | `make plot-two-hop`; `make reproduce-two-hop` |
| Figure 3 | `scripts/plot_two_hop.py`, `scripts/reproduce_two_hop_ablation.py` | `data/two_hop/ablation_risks.csv` | `make plot-two-hop`; `make reproduce-two-hop-ablation` |
| Figure 4 | `scripts/plot_small_ring_results.py` | `data/small_rings/main_figure_intervals.csv`, `minimax_grid.csv` | `make plot-small-rings` |
| Supplementary Figure 5 | `scripts/plot_small_ring_results.py` | `data/small_rings/full_grid_intervals.csv` | `make plot-full-grid` |
| Supplementary Table III | `scripts/reproduce_conditional_certificate.py` | `data/conditional_certificate/certificate_pairs.csv`, `event_envelopes.csv`, `table_aggregates.csv` | `make reproduce-conditional-certificate` |
| Supplementary Table IV | `scripts/reproduce_larger_rings.py` | `data/larger_rings/` | `make reproduce-large-rings` |
| 169/289/440 nonempty action counts | `scripts/verify_action_counts.py`, `src/exact_risk.py` | `data/action_count_checks.json` | `make verify-action-counts` |
| 216 configurations | `scripts/solve_small_ring_grid.py`, data-grid tests | `configs/small_ring_grid.json`, `data/small_rings/minimax_grid.csv` | `make test-grid`; `make solve-small-ring-grid` |

All code/data links are relative to the package root. There are no links to manuscript files.
