from __future__ import annotations

from math import ceil


def ring_neighbors(n: int, a: int, node: int) -> list[int]:
    """Return unique neighbors of node in R_{n,a}."""
    if n <= 0:
        raise ValueError("n must be positive")
    if a <= 0:
        raise ValueError("a must be positive")
    neighbors: set[int] = set()
    for step in range(1, a + 1):
        neighbors.add((node - step) % n)
        neighbors.add((node + step) % n)
    neighbors.discard(node)
    return sorted(neighbors)


def ring_distance(n: int, u: int, v: int) -> int:
    clockwise = (v - u) % n
    counterclockwise = (u - v) % n
    return min(clockwise, counterclockwise)


def clockwise_distance(n: int, u: int, v: int) -> int:
    return (v - u) % n


def counterclockwise_distance(n: int, u: int, v: int) -> int:
    return (u - v) % n


def min_hops_on_ring_lattice(n: int, a: int, u: int, v: int) -> int:
    return ceil(ring_distance(n, u, v) / a)


def clean_sink_reach_count(n: int, a: int, t: int) -> int:
    if t < 0:
        raise ValueError("t must be nonnegative")
    return min(n, 1 + 2 * a * t)

