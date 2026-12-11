PYTHON ?= python

.PHONY: test test-actions test-grid verify-action-counts plot-two-hop plot-small-rings plot-full-grid reproduce-two-hop reproduce-two-hop-ablation reproduce-conditional-certificate reproduce-large-rings solve-small-ring-grid verify-reproduction reproduce-all

test:
	$(PYTHON) -m unittest discover -s tests -v

test-actions:
	$(PYTHON) -m unittest discover -s tests -p test_package_data.py -v

test-grid:
	$(PYTHON) -m unittest discover -s tests -p test_package_data.py -v

verify-action-counts:
	$(PYTHON) -m scripts.verify_action_counts

plot-two-hop:
	$(PYTHON) -m scripts.plot_two_hop

plot-small-rings:
	$(PYTHON) -m scripts.plot_small_ring_results

plot-full-grid: plot-small-rings

reproduce-two-hop:
	$(PYTHON) -m scripts.reproduce_two_hop_exact

reproduce-two-hop-ablation:
	$(PYTHON) -m scripts.reproduce_two_hop_ablation

reproduce-conditional-certificate:
	$(PYTHON) -m scripts.reproduce_conditional_certificate

reproduce-large-rings:
	$(PYTHON) -m scripts.reproduce_larger_rings --include-common-pool

solve-small-ring-grid:
	$(PYTHON) -m scripts.solve_small_ring_grid

verify-reproduction:
	$(PYTHON) -m scripts.compare_reproduction

reproduce-all: reproduce-two-hop reproduce-two-hop-ablation reproduce-conditional-certificate reproduce-large-rings solve-small-ring-grid verify-reproduction
