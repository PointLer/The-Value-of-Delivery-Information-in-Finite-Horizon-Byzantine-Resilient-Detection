from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

from .graph import min_hops_on_ring_lattice, ring_neighbors


def sink_neighbor_sides(n: int, a: int, sink: int = 0) -> tuple[set[int], set[int]]:
    if 2 * a >= n:
        raise ValueError("sink-neighborhood diagnostics require 2a < n")
    clockwise = {(sink + step) % n for step in range(1, a + 1)}
    counterclockwise = {(sink - step) % n for step in range(1, a + 1)}
    return clockwise, counterclockwise


def sink_neighborhood(n: int, a: int, sink: int = 0) -> set[int]:
    clockwise, counterclockwise = sink_neighbor_sides(n, a, sink)
    return clockwise | counterclockwise


def neighborhood_cut_placement(n: int, a: int, budget: int, sink: int = 0) -> set[int]:
    """Return a sink-neighbor placement, opening outer nodes first as budget falls."""
    neighbors = sink_neighborhood(n, a, sink)
    if not 0 <= budget <= len(neighbors):
        raise ValueError("budget must lie between zero and 2a")
    if budget == len(neighbors):
        return neighbors
    clockwise, counterclockwise = sink_neighbor_sides(n, a, sink)
    removable = sorted(clockwise, key=lambda node: (node - sink) % n, reverse=True)
    removable.extend(
        sorted(counterclockwise, key=lambda node: (sink - node) % n, reverse=True)
    )
    placement = set(neighbors)
    for node in removable[: len(neighbors) - budget]:
        placement.remove(node)
    return placement


def clean_arrival_times(n: int, a: int, sink: int = 0) -> list[float]:
    return [float(min_hops_on_ring_lattice(n, a, source, sink)) for source in range(n)]


def arrival_times_avoiding_transmitters(
    n: int,
    a: int,
    blocked_transmitters: set[int],
    sink: int = 0,
) -> list[float]:
    """Shortest source-to-sink times when listed nodes cannot transmit."""
    if sink in blocked_transmitters:
        raise ValueError("sink cannot be a blocked transmitter")
    distances = [math.inf] * n
    distances[sink] = 0.0
    queue: deque[int] = deque([sink])
    while queue:
        receiver = queue.popleft()
        next_distance = distances[receiver] + 1.0
        for predecessor in ring_neighbors(n, a, receiver):
            if predecessor in blocked_transmitters:
                continue
            if next_distance >= distances[predecessor]:
                continue
            distances[predecessor] = next_distance
            queue.append(predecessor)
    return distances


def attack_arrival_times(
    n: int,
    a: int,
    compromised: set[int],
    mode: str,
    correctness: Sequence[bool],
    sink: int = 0,
) -> list[float]:
    """Return first-arrival times under the static Stage 2B attack modes."""
    clean = clean_arrival_times(n, a, sink)
    if mode in {"fdi", "pass"}:
        return clean
    blocked = arrival_times_avoiding_transmitters(n, a, compromised, sink)
    if mode == "boundary_cut":
        return blocked
    if mode == "suppress_correct":
        if len(correctness) != n:
            raise ValueError("correctness must contain one value per source")
        return [blocked[source] if correctness[source] else clean[source] for source in range(n)]
    raise ValueError(f"unsupported cut-set mode: {mode}")
