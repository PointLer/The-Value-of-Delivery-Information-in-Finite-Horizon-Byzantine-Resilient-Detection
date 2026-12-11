from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cutset import clean_arrival_times


REPRESENTATIONS = ("count", "id", "time", "full")


@dataclass(frozen=True)
class ObservableArrays:
    local_labels: np.ndarray
    arrived: np.ndarray
    same: np.ndarray
    opposite: np.ndarray
    first_arrivals: np.ndarray
    clean_hops: np.ndarray
    expected_sources: tuple[int, ...]


def clean_reachable_sources(n: int, a: int, horizon: int) -> tuple[int, ...]:
    clean_hops = np.asarray(clean_arrival_times(n, a), dtype=float)
    return tuple(
        source
        for source in range(1, n)
        if clean_hops[source] <= horizon
    )


def observable_arrays(
    n: int,
    a: int,
    emitted_labels: np.ndarray,
    arrived: np.ndarray,
    horizon: int,
) -> ObservableArrays:
    emitted = np.asarray(emitted_labels, dtype=np.int8)
    arrival = np.asarray(arrived, dtype=bool)
    if emitted.ndim != 2 or arrival.ndim != 3:
        raise ValueError("emitted_labels and arrived have incompatible dimensions")
    if arrival.shape[0] != emitted.shape[0] or arrival.shape[2] != n:
        raise ValueError("episode or source dimension mismatch")
    if not 0 <= horizon < arrival.shape[1]:
        raise ValueError("horizon is outside the arrival tensor")

    expected_sources = clean_reachable_sources(n, a, horizon)
    source_indices = np.asarray(expected_sources, dtype=int)
    local = emitted[:, 0]
    if source_indices.size:
        terminal_arrived = arrival[:, horizon, source_indices]
        source_labels = emitted[:, source_indices]
        same = terminal_arrived & (source_labels == local[:, None])
        opposite = terminal_arrived & (source_labels != local[:, None])
        first_arrivals = np.argmax(arrival[:, :, source_indices], axis=1).astype(
            np.int16
        )
        clean_hops_all = np.asarray(clean_arrival_times(n, a), dtype=np.int16)
        clean_hops = clean_hops_all[source_indices]
    else:
        shape = (emitted.shape[0], 0)
        terminal_arrived = np.zeros(shape, dtype=bool)
        same = np.zeros(shape, dtype=bool)
        opposite = np.zeros(shape, dtype=bool)
        first_arrivals = np.zeros(shape, dtype=np.int16)
        clean_hops = np.zeros(0, dtype=np.int16)
    if np.any(same & opposite):
        raise RuntimeError("an arrived token cannot be both same and opposite")
    if np.any((same | opposite) != terminal_arrived):
        raise RuntimeError("observable label status does not match arrival status")
    return ObservableArrays(
        local_labels=local,
        arrived=terminal_arrived,
        same=same,
        opposite=opposite,
        first_arrivals=first_arrivals,
        clean_hops=clean_hops,
        expected_sources=expected_sources,
    )


def count_state_keys(
    n: int,
    a: int,
    emitted_labels: np.ndarray,
    arrived: np.ndarray,
    horizon: int,
) -> list[tuple[int, ...]]:
    observable = observable_arrays(n, a, emitted_labels, arrived, horizon)
    same_count = observable.same.sum(axis=1, dtype=np.int16)
    opposite_count = observable.opposite.sum(axis=1, dtype=np.int16)
    missing_count = len(observable.expected_sources) - same_count - opposite_count
    rows = np.column_stack(
        (
            observable.local_labels,
            same_count,
            opposite_count,
            missing_count,
            np.full(len(same_count), horizon, dtype=np.int16),
        )
    )
    return [tuple(int(value) for value in row) for row in rows]


def id_state_keys(
    n: int,
    a: int,
    emitted_labels: np.ndarray,
    arrived: np.ndarray,
    horizon: int,
) -> list[tuple[int, ...]]:
    observable = observable_arrays(n, a, emitted_labels, arrived, horizon)
    status = np.zeros(observable.arrived.shape, dtype=np.int8)
    status[observable.same] = 1
    status[observable.opposite] = 2
    rows = np.column_stack(
        (
            observable.local_labels,
            status,
            np.full(len(status), horizon, dtype=np.int16),
        )
    )
    return [tuple(int(value) for value in row) for row in rows]


def time_state_keys(
    n: int,
    a: int,
    emitted_labels: np.ndarray,
    arrived: np.ndarray,
    horizon: int,
) -> list[tuple[int, ...]]:
    """Encode anonymous label counts by absolute first-arrival round."""
    observable = observable_arrays(n, a, emitted_labels, arrived, horizon)
    episode_count = emitted_labels.shape[0]
    same_histogram = np.zeros((episode_count, horizon), dtype=np.int16)
    opposite_histogram = np.zeros((episode_count, horizon), dtype=np.int16)
    for column in range(len(observable.expected_sources)):
        for round_index in range(1, horizon + 1):
            at_round = observable.first_arrivals[:, column] == round_index
            same_histogram[:, round_index - 1] += observable.same[:, column] & at_round
            opposite_histogram[:, round_index - 1] += (
                observable.opposite[:, column] & at_round
            )
    missing = (~observable.arrived).sum(axis=1, dtype=np.int16)
    rows: list[tuple[int, ...]] = []
    for episode in range(episode_count):
        values = [int(observable.local_labels[episode]), int(missing[episode])]
        for round_index in range(horizon):
            values.extend(
                (
                    int(same_histogram[episode, round_index]),
                    int(opposite_histogram[episode, round_index]),
                )
            )
        values.append(horizon)
        rows.append(tuple(values))
    return rows


def full_state_keys(
    n: int,
    a: int,
    emitted_labels: np.ndarray,
    arrived: np.ndarray,
    horizon: int,
) -> list[tuple[int, ...]]:
    observable = observable_arrays(n, a, emitted_labels, arrived, horizon)
    episode_count = emitted_labels.shape[0]
    rows: list[tuple[int, ...]] = []
    for episode in range(episode_count):
        values = [int(observable.local_labels[episode])]
        for column in range(len(observable.expected_sources)):
            if not observable.arrived[episode, column]:
                values.extend((0, -1))
            elif observable.same[episode, column]:
                values.extend((1, int(observable.first_arrivals[episode, column])))
            else:
                values.extend((2, int(observable.first_arrivals[episode, column])))
        values.append(horizon)
        rows.append(tuple(values))
    return rows


ENCODERS = {
    "count": count_state_keys,
    "id": id_state_keys,
    "time": time_state_keys,
    "full": full_state_keys,
}


def majority_decision_from_key(
    representation: str,
    key: tuple[int, ...],
) -> int | None:
    local = int(key[0])
    if representation == "count":
        same_count = int(key[1])
        opposite_count = int(key[2])
    elif representation == "id":
        statuses = key[1:-1]
        same_count = sum(status == 1 for status in statuses)
        opposite_count = sum(status == 2 for status in statuses)
    elif representation == "time":
        histogram = key[2:-1]
        same_count = sum(int(value) for value in histogram[0::2])
        opposite_count = sum(int(value) for value in histogram[1::2])
    elif representation == "full":
        statuses = key[1:-1:2]
        same_count = sum(status == 1 for status in statuses)
        opposite_count = sum(status == 2 for status in statuses)
    else:
        raise ValueError(f"unknown representation: {representation}")
    relative_margin = 1 + same_count - opposite_count
    if relative_margin > 0:
        return local
    if relative_margin < 0:
        return 1 - local
    return None
