"""Recompute selected-attack Monte Carlo results from saved pools and seeds."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from src.defender_attacker_game import REGIME_A_MECHANISMS, make_game_batch
from src.exact_risk import root_groups
from src.monte_carlo import prediction_errors


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "larger_rings"
OUT = ROOT / "outputs" / "larger_rings"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def action_text(action) -> str:
    source, relay, placement = action
    return f"{source}/{relay}|{','.join(map(str, placement))}"


def run_selected(max_configs: int | None = None) -> tuple[list[dict], list[dict]]:
    manifest = json.loads((DATA / "run_manifest.json").read_text(encoding="utf-8"))
    configs = manifest["configurations"][:max_configs]
    selection_rows: list[dict] = []
    evaluation_rows: list[dict] = []
    for index, config in enumerate(configs, start=1):
        n, a, m, deadline, p = (
            int(config["n"]), int(config["a"]), int(config["m"]),
            int(config["T"]), float(config["p"]),
        )
        pool_id = f"{n}-{a}-{m}"
        placements = [tuple(map(int, value)) for value in manifest["pools"][pool_id]["placements"]]
        actions = [(source, relay, placement) for source, relay in REGIME_A_MECHANISMS for placement in placements]
        groups = root_groups(n, a, deadline)
        selection_seed = int(config["selection_seed"])
        evaluation_seed = int(config["evaluation_seed"])
        selection_batch = make_game_batch(n, deadline + 1, p, int(manifest["selection_episodes"]), selection_seed)
        action_counts = []
        for action_index, action in enumerate(actions):
            majority, wpef, tie_count = prediction_errors(n, a, deadline, action, selection_batch, groups)
            majority_count, wpef_count = int(majority.sum()), int(wpef.sum())
            action_counts.append((majority_count, wpef_count))
            selection_rows.append({
                "n": n, "a": a, "m": m, "T": deadline, "p": p,
                "candidate_pool_id": pool_id, "action_index": action_index,
                "action_id": action_text(action), "majority_errors": majority_count,
                "wpef_errors": wpef_count, "episodes": int(manifest["selection_episodes"]),
                "selection_seed": selection_seed, "majority_ties": tie_count,
            })
        selected_index = np.argmax(np.asarray(action_counts, dtype=np.int64), axis=0)
        evaluation_batch = make_game_batch(n, deadline + 1, p, int(manifest["evaluation_episodes"]), evaluation_seed)
        eta = math.sqrt(math.log(4 * len(actions) / 0.05) / (2 * int(manifest["evaluation_episodes"])))
        for method_index, method in enumerate(("Majority", "WPEF")):
            action_index = int(selected_index[method_index])
            action = actions[action_index]
            majority, wpef, _ = prediction_errors(n, a, deadline, action, evaluation_batch, groups)
            error_count = int((majority if method_index == 0 else wpef).sum())
            rate = error_count / int(manifest["evaluation_episodes"])
            evaluation_rows.append({
                "n": n, "a": a, "m": m, "T": deadline, "p": p,
                "candidate_pool_id": pool_id, "method": method,
                "placement": ",".join(map(str, action[2])),
                "source_policy": action[0], "relay_policy": action[1],
                "selected_action_index": action_index,
                "selection_errors": action_counts[action_index][method_index],
                "selection_episodes": int(manifest["selection_episodes"]),
                "selection_seed": selection_seed, "evaluation_errors": error_count,
                "evaluation_episodes": int(manifest["evaluation_episodes"]),
                "evaluation_seed": evaluation_seed, "evaluation_risk": rate,
                "lower": max(0.0, rate - eta), "upper": min(1.0, rate + eta),
                "reported_hoeffding_half_width": eta, "candidate_count": len(actions),
                "tie_rule": "fair_randomized" if method_index == 0 else "sink_following",
                "wpef_erasure_rule": "deadline_missing_only",
            })
        print(f"selected protocol {index}/{len(configs)}: {pool_id}, T={deadline}, p={p}", flush=True)
    return selection_rows, evaluation_rows


def run_common_pool() -> tuple[list[dict], list[dict]]:
    manifest = json.loads((DATA / "run_manifest.json").read_text(encoding="utf-8"))
    action_rows: list[dict] = []
    summary_rows: list[dict] = []
    for key, spec in manifest["common_pools"].items():
        n, a, m, deadline = map(int, key.split("-"))
        pool_id = key
        p = 0.7
        actions = []
        for action_id in spec["actions"]:
            source_relay, placement_text = action_id.split("|")
            source, relay = source_relay.split("/")
            placement = tuple(int(value) for value in placement_text.split(",") if value)
            actions.append((source, relay, placement))
        batch = make_game_batch(n, deadline + 1, p, 20000, int(spec["evaluation_seed"]))
        groups = root_groups(n, a, deadline)
        counts = []
        for action_index, action in enumerate(actions):
            majority, wpef, tie_count = prediction_errors(n, a, deadline, action, batch, groups)
            values = (int(majority.sum()), int(wpef.sum()))
            counts.append(values)
            action_rows.append({
                "n": n, "a": a, "m": m, "T": deadline, "p": p,
                "candidate_pool_id": pool_id, "action_index": action_index,
                "action_id": action_text(action), "majority_errors": values[0],
                "wpef_errors": values[1], "episodes": 20000,
                "evaluation_seed": int(spec["evaluation_seed"]), "majority_ties": tie_count,
            })
        matrix = np.asarray(counts, dtype=np.int64)
        winners = np.argmax(matrix, axis=0)
        maxima = matrix.max(axis=0) / 20000
        eta = math.sqrt(math.log(4 * len(actions) / 0.05) / (2 * 20000))
        summary_rows.append({
            "n": n, "a": a, "m": m, "T": deadline, "p": p,
            "candidate_pool_id": pool_id, "candidate_placements": len(spec["union_placements"]),
            "candidate_actions": len(actions), "evaluation_seed": int(spec["evaluation_seed"]),
            "evaluation_episodes": 20000, "majority_candidate_max": maxima[0],
            "majority_lower": max(0.0, maxima[0] - eta), "majority_upper": min(1.0, maxima[0] + eta),
            "wpef_candidate_max": maxima[1], "wpef_lower": max(0.0, maxima[1] - eta),
            "wpef_upper": min(1.0, maxima[1] + eta), "reported_hoeffding_half_width": eta,
            "majority_argmax": action_text(actions[int(winners[0])]),
            "wpef_argmax": action_text(actions[int(winners[1])]),
        })
    return action_rows, summary_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-configs", type=int, default=None,
                        help="run a leading subset for a smoke check; omit to process all saved configs")
    parser.add_argument("--include-common-pool", action="store_true",
                        help="also recompute the recorded 12-configuration common-pool audit")
    args = parser.parse_args()
    selection, evaluations = run_selected(args.max_configs)
    write_csv(OUT / "selection_action_counts_recomputed.csv", selection)
    write_csv(OUT / "selected_evaluation_recomputed.csv", evaluations)
    if args.include_common_pool:
        actions, summary = run_common_pool()
        write_csv(OUT / "common_pool_action_counts_recomputed.csv", actions)
        write_csv(OUT / "common_pool_summary_recomputed.csv", summary)
    print(f"wrote {len(selection)} selection counts and {len(evaluations)} selected evaluations")


if __name__ == "__main__":
    main()
