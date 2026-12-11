"""Finite-horizon Regime-A attack and synchronous delivery model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cutset import arrival_times_avoiding_transmitters, clean_arrival_times


REGIME_A_MECHANISMS = tuple(
    (source, relay)
    for source in ("emit_wrong", "emit_correct")
    for relay in ("pass_all", "block_correct", "block_wrong", "boundary_cut")
)


@dataclass(frozen=True)
class GameBatch:
    states: np.ndarray
    observations: np.ndarray
    tie_labels: np.ndarray


@dataclass(frozen=True)
class GameEvaluation:
    emitted_labels: np.ndarray
    arrived: np.ndarray


def make_game_batch(n: int, t_sat: int, p: float, episodes: int, seed: int) -> GameBatch:
    """Sample states, conditionally independent sensors, and tie bits in order."""
    rng = np.random.default_rng(seed)
    states = rng.integers(0, 2, size=episodes, dtype=np.int8)
    correct = rng.random((episodes, n)) < p
    observations = np.where(correct, states[:, None], 1 - states[:, None]).astype(np.int8)
    tie_labels = rng.integers(0, 2, size=(episodes, t_sat + 1), dtype=np.int8)
    return GameBatch(states, observations, tie_labels)


def evaluate_game_mechanism(
    n: int,
    a: int,
    placement: tuple[int, ...] | set[int],
    regime: str,
    source_policy: str,
    relay_policy: str,
    batch: GameBatch,
) -> GameEvaluation:
    """Apply one of the eight fixed source/relay policies and deliver tokens."""
    if regime != "A":
        raise ValueError("only the declared eight-policy Regime-A model is included")
    if (source_policy, relay_policy) not in REGIME_A_MECHANISMS:
        raise ValueError("unknown source/relay policy")
    compromised = tuple(sorted(set(placement)))
    if 0 in compromised or any(node < 0 or node >= n for node in compromised):
        raise ValueError("the sink cannot be compromised and node IDs must be in range")

    emitted = batch.observations.copy()
    if compromised:
        indices = np.asarray(compromised, dtype=int)
        if source_policy == "emit_wrong":
            emitted[:, indices] = 1 - batch.states[:, None]
        else:
            emitted[:, indices] = batch.states[:, None]

    clean_times = np.asarray(clean_arrival_times(n, a), dtype=float)
    blocked_times = np.asarray(
        arrival_times_avoiding_transmitters(n, a, set(compromised)), dtype=float
    )
    if relay_policy == "pass_all":
        source_times = np.broadcast_to(clean_times, emitted.shape)
    elif relay_policy == "boundary_cut":
        source_times = np.broadcast_to(blocked_times, emitted.shape)
    else:
        should_block = (
            emitted == batch.states[:, None]
            if relay_policy == "block_correct"
            else emitted != batch.states[:, None]
        )
        source_times = np.where(should_block, blocked_times[None, :], clean_times[None, :])

    rounds = np.arange(batch.tie_labels.shape[1])
    arrived = source_times[:, None, :] <= rounds[None, :, None]
    return GameEvaluation(emitted, arrived)
