"""Exhaustively recompute the two-hop Majority/Drop-one/WPEF risk table."""
from __future__ import annotations

import csv
import itertools
import json
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "tables" / "two_hop_ablation_recomputed.csv"
METHODS = tuple(itertools.product(("wrong", "correct"), ("PA", "BC", "BW", "CUT")))


def node_sets(q: int):
    return tuple(range(1, q + 1)), tuple(range(q + 1, 2 * q + 1))


def sensor_records(q: int, p: Fraction):
    n = 2 * q + 1
    for state in (-1, 1):
        for observations in itertools.product((-1, 1), repeat=n):
            correct = sum(value == state for value in observations)
            probability = p**correct * (1 - p) ** (n - correct)
            yield state, observations, probability


def block_hit(relay: str, label: int, state: int) -> bool:
    return (relay == "BC" and label == state) or (relay == "BW" and label == -state)


def episode(q: int, state: int, observations: tuple[int, ...], action):
    parents, children = node_sets(q)
    if action is None:
        compromised, source, relay = set(), "", "PA"
    else:
        compromised, source, relay = set(action[0]), action[1], action[2]
    labels = list(observations)
    for node in compromised:
        labels[node] = -state if source == "wrong" else state
    arrival = [0] + [None] * (2 * q)
    for parent, child in zip(parents, children):
        arrival[parent] = None if parent in compromised and (
            relay == "CUT" or block_hit(relay, labels[parent], state)
        ) else 1
        survives = not (
            child in compromised and (relay == "CUT" or block_hit(relay, labels[child], state))
        ) and not (
            parent in compromised and (relay == "CUT" or block_hit(relay, labels[child], state))
        )
        arrival[child] = 2 if survives else None
    return tuple(labels), tuple(arrival)


def decide(q: int, labels, arrival, method: str):
    parents, children = node_sets(q)
    groups = tuple(zip(parents, children))
    def group_flag(group):
        received = sum(arrival[node] is not None for node in group)
        late = sum(arrival[node] is not None and arrival[node] > (1 if node in parents else 2) for node in group)
        return (2 - received + late) / 2.0
    abnormal = tuple(group_flag(group) for group in groups)
    if method == "WPEF":
        keep = tuple(node for i, group in enumerate(groups) if abnormal[i] == 0 for node in group)
    elif method == "Drop1":
        if max(abnormal) == 0:
            keep = tuple(node for group in groups for node in group)
        else:
            deleted = max(range(len(groups)), key=lambda i: (abnormal[i], -i))
            keep = tuple(node for i, group in enumerate(groups) if i != deleted for node in group)
    elif method == "Majority":
        keep = tuple(range(1, 2 * q + 1))
    else:
        raise ValueError(method)
    score = labels[0] + sum(labels[node] for node in keep if arrival[node] is not None)
    prediction = 1 if score > 0 else -1 if score < 0 else labels[0]
    return prediction, score == 0, tuple(int(value > 0) for value in abnormal)


def risk_and_stats(q: int, p: Fraction, action, method: str):
    risk = Fraction(0)
    ties = Fraction(0)
    multi_abnormal = Fraction(0)
    for state, observations, probability in sensor_records(q, p):
        labels, arrival = episode(q, state, observations, action)
        prediction, tie, abnormal = decide(q, labels, arrival, method)
        risk += probability * Fraction(int(prediction != state), 2)
        ties += probability * Fraction(int(tie), 2)
        multi_abnormal += probability * Fraction(int(sum(abnormal) >= 2), 2)
    return risk, ties, multi_abnormal


def legal_actions(q: int):
    nodes = tuple(range(1, 2 * q + 1))
    yield None
    for size in (1, 2):
        for placement in itertools.combinations(nodes, size):
            for source, relay in METHODS:
                yield placement, source, relay


def archived_reference(q: int, p: float) -> float:
    path = ROOT / "data" / "two_hop" / "ablation_risks.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next(item for item in rows if int(item["q"]) == q and abs(float(item["p"]) - p) < 1e-12 and item["method"] == "WPEF")
    return float(row["reference"])


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for q, p_float in ((3, .70), (3, .80), (4, .70), (4, .80)):
        p = Fraction(str(p_float))
        actions = list(legal_actions(q))
        expected = 1 + 8 * (2 * q) + 8 * (2 * q * (2 * q - 1) // 2)
        if len(actions) != expected:
            raise AssertionError((q, len(actions), expected))
        reference = archived_reference(q, p_float)
        for method in ("Majority", "Drop1", "WPEF"):
            outcomes = [(risk_and_stats(q, p, action, method), action) for action in actions]
            worst_risk = max(result[0][0] for result in outcomes)
            tied = [(stats, action) for stats, action in outcomes if stats[0] == worst_risk]
            stats, action = max(
                tied,
                key=lambda item: (-1, (), "", "") if item[1] is None else (0, tuple(item[1][0]), item[1][1], item[1][2]),
            )
            worst_action = [[], "clean", "clean"] if action is None else [list(action[0]), action[1], action[2]]
            rows.append({
                "q": q, "n": 2 * q + 1, "p": p_float, "method": method,
                "action_count_including_clean": len(actions),
                "clean_action_count": 1,
                "single_action_count": 8 * (2 * q),
                "pair_action_count": 8 * (2 * q * (2 * q - 1) // 2),
                "max_risk": float(worst_risk), "tie_at_worst": float(stats[1]),
                "max_probability_at_least_two_abnormal_groups": float(max(value[0][2] for value in outcomes)),
                "worst_action": json.dumps(worst_action, separators=(",", ":")),
                "archived_reference": reference,
            })
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} exact risk rows to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
