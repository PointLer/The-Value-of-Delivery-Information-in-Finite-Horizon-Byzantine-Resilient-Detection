"""Enumerate and verify the released attack-action counts."""
from __future__ import annotations

from src.exact_risk import attack_actions


def total_actions(n: int, budget: int) -> tuple[int, int]:
    nonempty = len(attack_actions(n, budget))
    return nonempty, nonempty + 1  # the attack-free action occurs once


def main() -> None:
    actual = {
        "two_hop_q3_m2": total_actions(7, 2),
        "two_hop_q4_m2": total_actions(9, 2),
        "R11_2_m2": total_actions(11, 2),
    }
    expected = {
        "two_hop_q3_m2": (168, 169),
        "two_hop_q4_m2": (288, 289),
        "R11_2_m2": (440, 441),
    }
    for name, values in actual.items():
        if values != expected[name]:
            raise SystemExit(f"{name}: expected {expected[name]}, got {values}")
        print(f"{name}: {values[0]} nonempty + 1 clean = {values[1]}")


if __name__ == "__main__":
    main()
