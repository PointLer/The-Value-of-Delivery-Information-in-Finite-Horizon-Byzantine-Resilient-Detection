"""Finite-support risk calculations for the released fixed attack model."""
from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations, product
from typing import Callable, Hashable

import numpy as np
from scipy.optimize import linprog

from .cutset import clean_arrival_times
from .defender_attacker_game import (
    REGIME_A_MECHANISMS,
    GameBatch,
    evaluate_game_mechanism,
    make_game_batch,
)
from .graph import ring_neighbors
from .stage4_exact_information import ENCODERS


def nonempty_placements(n: int, budget: int) -> list[tuple[int, ...]]:
    """Enumerate every nonempty compromised set of size at most budget."""
    return [
        nodes
        for size in range(1, budget + 1)
        for nodes in combinations(range(1, n), size)
    ]


def attack_actions(n: int, budget: int) -> list[tuple[str, str, tuple[int, ...]]]:
    return [
        (source, relay, nodes)
        for source, relay in REGIME_A_MECHANISMS
        for nodes in nonempty_placements(n, budget)
    ]


def sensor_batch(n: int, horizon_count: int, p: float) -> tuple[GameBatch, np.ndarray]:
    """Enumerate both hypotheses and all binary sensor vectors exactly in support."""
    patterns = np.asarray(list(product((0, 1), repeat=n)), dtype=np.int8)
    observations = np.vstack((patterns, patterns))
    states = np.r_[np.zeros(len(patterns), dtype=np.int8), np.ones(len(patterns), dtype=np.int8)]
    correct = (observations == states[:, None]).sum(axis=1)
    probabilities = 0.5 * np.power(p, correct) * np.power(1.0 - p, n - correct)
    probabilities /= probabilities.sum()
    batch = GameBatch(
        states=states,
        observations=observations,
        tie_labels=np.zeros((len(states), horizon_count), dtype=np.int8),
    )
    return batch, probabilities


def majority_error(labels: np.ndarray, arrived: np.ndarray, states: np.ndarray) -> np.ndarray:
    score = ((2 * labels - 1) * arrived).sum(axis=1)
    prediction = (score > 0).astype(np.int8)
    ties = score == 0
    prediction[ties] = labels[ties, 0]
    return prediction != states


def root_groups(n: int, a: int, horizon: int) -> dict[int, list[int]]:
    """Return fixed increasing-ID BFS root-child groups of clean-reachable sources."""
    parent = {0: -1}
    queue = deque([0])
    while queue:
        node = queue.popleft()
        for neighbor in ring_neighbors(n, a, node):
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)
    clean = clean_arrival_times(n, a)
    groups: dict[int, list[int]] = defaultdict(list)
    for source in range(1, n):
        if clean[source] > horizon:
            continue
        node = source
        while parent[node] != 0:
            node = parent[node]
        groups[node].append(source)
    return {root: groups[root] for root in sorted(groups)}


def randomized_minimax(
    n: int,
    a: int,
    horizon: int,
    p: float,
    budget: int,
    representation: str,
    encoder: Callable = None,
) -> tuple[float, float, int, int]:
    """Solve the finite LP over randomized rules under the clean-risk budget.

    Each distinct observable record receives a probability of deciding +1.
    The objective minimizes the maximum unconditional error over all nonempty
    legal actions.  The clean action is represented once, solely to impose its
    nominal-risk constraint.
    """
    if encoder is None:
        encoder = ENCODERS[representation]
    batch, probabilities = sensor_batch(n, horizon + 1, p)
    states = batch.states
    actions = attack_actions(n, budget)
    record_index: dict[Hashable, int] = {}
    evaluations = []
    for action in actions:
        source, relay, placement = action
        evaluation = evaluate_game_mechanism(n, a, placement, "A", source, relay, batch)
        records = encoder(n, a, evaluation.emitted_labels, evaluation.arrived, horizon)
        ids = np.empty(len(records), dtype=np.int32)
        for row, value in enumerate(records):
            key = tuple(value)
            if key not in record_index:
                record_index[key] = len(record_index)
            ids[row] = record_index[key]
        evaluations.append((evaluation, ids))

    clean_eval = evaluate_game_mechanism(n, a, (), "A", "emit_correct", "pass_all", batch)
    clean_records = encoder(n, a, clean_eval.emitted_labels, clean_eval.arrived, horizon)
    clean_ids = np.asarray([record_index.setdefault(tuple(key), len(record_index)) for key in clean_records], dtype=np.int32)
    # If a clean-only observable key was added, expand every action's IDs in
    # the coefficient-building pass; this is handled by the final state_count.
    state_count = len(record_index)

    def risk_coefficients(evaluation, ids):
        plus = np.bincount(ids[states == 1], weights=probabilities[states == 1], minlength=state_count)
        minus = np.bincount(ids[states == 0], weights=probabilities[states == 0], minlength=state_count)
        return float(plus.sum()), minus - plus

    action_terms = [risk_coefficients(ev, ids) for ev, ids in evaluations]
    clean_base, clean_slope = risk_coefficients(clean_eval, clean_ids)
    nominal = float(np.dot(probabilities, majority_error(
        clean_eval.emitted_labels, clean_eval.arrived[:, horizon, :], states
    )))

    matrix = np.asarray([np.r_[slope, -1.0] for _, slope in action_terms])
    rhs = np.asarray([-base for base, _ in action_terms])
    matrix = np.vstack((matrix, np.r_[clean_slope, 0.0]))
    rhs = np.r_[rhs, nominal - clean_base]
    result = linprog(
        np.r_[np.zeros(state_count), 1.0],
        A_ub=matrix,
        b_ub=rhs,
        bounds=[(0.0, 1.0)] * state_count + [(0.0, 1.0)],
        method="highs",
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"finite randomized-rule LP failed: {result.message}")
    return float(result.fun), nominal, len(actions), state_count
