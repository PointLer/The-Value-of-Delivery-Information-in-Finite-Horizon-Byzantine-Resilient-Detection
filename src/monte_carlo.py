"""Sampling helpers for the recorded candidate-pool evaluation protocol."""
from __future__ import annotations

import numpy as np

from .defender_attacker_game import GameBatch, evaluate_game_mechanism
from .wpef import predict as wpef_predict


def prediction_errors(n: int, a: int, horizon: int, action, batch: GameBatch, groups: dict[int, list[int]]):
    source, relay, placement = action
    result = evaluate_game_mechanism(n, a, placement, "A", source, relay, batch)
    labels = result.emitted_labels
    arrived = result.arrived[:, horizon, :]
    score = ((2 * labels - 1) * arrived).sum(axis=1)
    ties = score == 0
    majority = (score > 0).astype(np.int8)
    majority[ties] = batch.tie_labels[ties, horizon]
    wpef = wpef_predict(labels, arrived, groups)
    return (majority != batch.states), (wpef != batch.states), int(ties.sum())
