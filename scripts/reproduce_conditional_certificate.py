"""Recompute event-conditional WPEF risks for the finite R(11,2) experiment."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from src.defender_attacker_game import REGIME_A_MECHANISMS, evaluate_game_mechanism
from src.exact_risk import attack_actions, root_groups, sensor_batch
from src.wpef import predict as wpef_predict


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "conditional_certificate"
OUT = ROOT / "outputs" / "conditional_certificate"
N, A, DEADLINE, BUDGET, P = 11, 2, 3, 2, 0.7


def action_name(source: str, relay: str, placement: tuple[int, ...]) -> str:
    return f"{source}/{relay}|{','.join(map(str, placement))}"


def certificate(k: int, lam: int, p: float) -> float:
    honest = k - lam
    if honest <= 0:
        return 0.0
    half_threshold = k / 2
    result = 0.0
    for correct in range(honest + 1):
        term = math.comb(honest, correct) * p**correct * (1.0 - p) ** (honest - correct)
        if correct < half_threshold:
            result += term
        elif k % 2 == 0 and correct == k // 2:
            result += max(0.0, honest - half_threshold) / honest * term
    return result


def run() -> tuple[list[dict], list[dict], list[dict]]:
    batch, probability = sensor_batch(N, DEADLINE + 1, P)
    states = batch.states
    groups = root_groups(N, A, DEADLINE)
    if groups != {1: [1, 3, 5], 2: [2, 4, 6], 9: [7, 8, 9], 10: [10]}:
        raise AssertionError(f"unexpected fixed BFS groups: {groups}")
    actions = sorted(attack_actions(N, BUDGET), key=lambda item: action_name(*item))
    if len(actions) != 440:
        raise AssertionError(f"expected 440 nonempty attacks, found {len(actions)}")

    pairs: list[dict] = []
    group_ids = tuple(groups)
    for source, relay, placement in actions:
        evaluation = evaluate_game_mechanism(N, A, placement, "A", source, relay, batch)
        available = evaluation.arrived[:, DEADLINE, :]
        prediction = wpef_predict(evaluation.emitted_labels, available, groups)
        errors = prediction != states
        code = np.zeros(len(states), dtype=np.int16)
        for bit, members in enumerate(groups.values()):
            complete = available[:, members].all(axis=1)
            code |= (~complete).astype(np.int16) << bit
        for mask in sorted(np.unique(code).tolist(), key=lambda item: (int(item).bit_count(), int(item))):
            selected = code == mask
            event_probability = float(probability[selected].sum())
            if event_probability <= 0.0:
                continue
            r = int(mask).bit_count()
            erased = {group_ids[bit] for bit in range(len(group_ids)) if int(mask) & (1 << bit)}
            remaining_sizes = [len(members) for group, members in groups.items() if group not in erased]
            k = 1 + sum(remaining_sizes)
            lam = sum(sorted(remaining_sizes, reverse=True)[: BUDGET - r])
            joint_error = float(probability[selected] @ errors[selected].astype(float))
            conditional_risk = joint_error / event_probability
            bound = certificate(k, lam, P)
            pairs.append({
                "n": N, "a": A, "T": DEADLINE, "m": BUDGET, "p": P,
                "attack_id": action_name(source, relay, placement),
                "compromised_set": ",".join(map(str, placement)),
                "actual_attack_size": len(placement), "source_policy": source,
                "relay_policy": relay, "erasure_code": int(mask),
                "J": ",".join(map(str, sorted(erased))), "r": r,
                "K": k, "Lambda": lam, "event_probability": event_probability,
                "joint_error_probability": joint_error,
                "conditional_risk": conditional_risk, "certificate": bound,
                "slack": bound - conditional_risk,
                "wpef_erasure_rule": "deadline_missing_only",
            })

    event_rows = []
    for mask in sorted({row["erasure_code"] for row in pairs}, key=lambda item: (int(item).bit_count(), item)):
        subset = [row for row in pairs if row["erasure_code"] == mask]
        worst = max(row["conditional_risk"] for row in subset)
        argmax = min(row["attack_id"] for row in subset if abs(row["conditional_risk"] - worst) <= 1e-12)
        selected_row = next(row for row in subset if row["attack_id"] == argmax and abs(row["conditional_risk"] - worst) <= 1e-12)
        event_rows.append({
            "J": selected_row["J"], "r": selected_row["r"], "K": selected_row["K"],
            "Lambda": selected_row["Lambda"], "positive_probability_pairs": len(subset),
            "maximum_conditional_risk": worst,
            "certificate": selected_row["certificate"],
            "gap": selected_row["certificate"] - worst,
            "argmax_attack": argmax,
            "argmax_event_probability": selected_row["event_probability"],
        })

    table_rows = []
    buckets: list[dict] = []
    for event in event_rows:
        bucket = next((candidate for candidate in buckets
                       if candidate["key"] == (event["r"], event["K"], event["Lambda"])
                       and abs(candidate["risk"] - event["maximum_conditional_risk"]) < 1e-12
                       and abs(candidate["bound"] - event["certificate"]) < 1e-12), None)
        if bucket is None:
            bucket = {"key": (event["r"], event["K"], event["Lambda"]),
                      "risk": event["maximum_conditional_risk"],
                      "bound": event["certificate"], "events": []}
            buckets.append(bucket)
        bucket["events"].append(event)
    for bucket in buckets:
        r, k, lam = bucket["key"]
        risk, bound = bucket["risk"], bucket["bound"]
        table_rows.append({
            "r": r, "J_sets": ";".join(row["J"] for row in bucket["events"]),
            "K": k, "Lambda": lam,
            "positive_probability_pairs": sum(row["positive_probability_pairs"] for row in bucket["events"]),
            "maximum_conditional_risk": risk, "certificate": bound,
            "gap_pp": 100.0 * (bound - risk),
        })
    table_rows.sort(key=lambda row: (row["r"], row["K"], row["Lambda"], row["J_sets"]))
    return pairs, event_rows, table_rows


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    pairs, events, table = run()
    counts = {r: sum(row["positive_probability_pairs"] for row in events if row["r"] == r) for r in (0, 1, 2)}
    if len(pairs) != 452 or counts != {0: 220, 1: 86, 2: 146}:
        raise AssertionError((len(pairs), counts))
    write_rows(OUT / "certificate_pairs_recomputed.csv", pairs)
    write_rows(OUT / "event_envelopes_recomputed.csv", events)
    write_rows(OUT / "table_aggregates_recomputed.csv", table)
    print(f"recomputed {len(pairs)} positive-probability attack/event pairs; counts by r={counts}")


if __name__ == "__main__":
    main()
