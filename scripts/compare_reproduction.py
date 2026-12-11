"""Compare regenerated aggregates with the released records at full precision."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-10


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def near(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


def compare_rows(name, old_rows, new_rows, key_fn, exact_fields, float_fields):
    old = {key_fn(row): row for row in old_rows}
    new = {key_fn(row): row for row in new_rows}
    errors = []
    if len(old) != len(old_rows) or len(new) != len(new_rows):
        errors.append("duplicate keys")
    if old.keys() != new.keys():
        errors.append(f"key set differs (released={len(old)}, regenerated={len(new)})")
    for key in old.keys() & new.keys():
        for item in exact_fields:
            old_field, new_field = item if isinstance(item, tuple) else (item, item)
            if str(old[key][old_field]) != str(new[key][new_field]):
                errors.append(f"{key}: {old_field} differs")
                break
        for item in float_fields:
            old_field, new_field = item if isinstance(item, tuple) else (item, item)
            if not near(old[key][old_field], new[key][new_field]):
                errors.append(f"{key}: {old_field} differs ({old[key][old_field]} vs {new[key][new_field]})")
                break
    return {"status": "PASS" if not errors else "FAIL", "released_rows": len(old_rows),
            "regenerated_rows": len(new_rows), "max_error_examples": errors[:8]}


def main() -> None:
    report = {}
    old = read(ROOT / "data" / "two_hop" / "exact_information_risks.csv")
    new = read(ROOT / "outputs" / "tables" / "two_hop_exact_risks_recomputed.csv")
    report["two_hop_exact"] = compare_rows(
        "two-hop exact", old, new,
        lambda r: (int(r["q"]), int(r["m"]), int(r["T"]), float(r["p"])),
        ("detector_type",), ("id_full_exact", "time_exact", "count_exact"),
    )

    old = read(ROOT / "data" / "two_hop" / "ablation_risks.csv")
    new = read(ROOT / "outputs" / "tables" / "two_hop_ablation_recomputed.csv")
    report["two_hop_ablation"] = compare_rows(
        "two-hop ablation", old, new,
        lambda r: (int(r["q"]), float(r["p"]), r["method"]),
        (("action_count", "action_count_including_clean"),), ("max_risk", ("reference", "archived_reference")),
    )

    old = read(ROOT / "data" / "conditional_certificate" / "certificate_pairs.csv")
    new = read(ROOT / "outputs" / "conditional_certificate" / "certificate_pairs_recomputed.csv")
    report["conditional_pairs"] = compare_rows(
        "conditional pairs", old, new,
        lambda r: (r["attack_id"], int(r["erasure_code"])),
        ("J", "r", "K", "Lambda", "wpef_erasure_rule"),
        ("event_probability", "joint_error_probability", "conditional_risk", "certificate", "slack"),
    )
    old = read(ROOT / "data" / "conditional_certificate" / "table_aggregates.csv")
    new = read(ROOT / "outputs" / "conditional_certificate" / "table_aggregates_recomputed.csv")
    report["conditional_table"] = compare_rows(
        "conditional aggregate", old, new,
        lambda r: (int(r["r"]), r["J_sets"], int(r["K"]), int(r["Lambda"])),
        ("positive_probability_pairs",), ("maximum_conditional_risk", "certificate", "gap_pp"),
    )

    old = read(ROOT / "data" / "larger_rings" / "selection_action_counts.csv")
    new = read(ROOT / "outputs" / "larger_rings" / "selection_action_counts_recomputed.csv")
    report["large_ring_selection"] = compare_rows(
        "large-ring selection", old, new,
        lambda r: (int(r["n"]), int(r["a"]), int(r["m"]), int(r["T"]), float(r["p"]), int(r["action_index"])),
        ("action_id", "majority_errors", "wpef_errors", "episodes", "selection_seed", "majority_ties"), (),
    )
    old = read(ROOT / "data" / "larger_rings" / "selected_evaluation.csv")
    new = read(ROOT / "outputs" / "larger_rings" / "selected_evaluation_recomputed.csv")
    report["large_ring_evaluation"] = compare_rows(
        "large-ring evaluation", old, new,
        lambda r: (int(r["n"]), int(r["a"]), int(r["m"]), int(r["T"]), float(r["p"]), r["method"]),
        ("placement", "source_policy", "relay_policy", "selected_action_index", "selection_errors",
         "selection_episodes", "selection_seed", "evaluation_errors", "evaluation_episodes",
         "evaluation_seed", "candidate_count", "tie_rule", "wpef_erasure_rule"),
        ("evaluation_risk", "lower", "upper", ("hoeffding_eta", "reported_hoeffding_half_width")),
    )
    old = read(ROOT / "data" / "larger_rings" / "common_pool_action_counts.csv")
    new = read(ROOT / "outputs" / "larger_rings" / "common_pool_action_counts_recomputed.csv")
    report["large_ring_common_pool_actions"] = compare_rows(
        "large-ring common-pool actions", old, new,
        lambda r: (int(r["n"]), int(r["a"]), int(r["m"]), int(r["T"]), int(r["action_index"])),
        ("action_id", "majority_errors", "wpef_errors", "episodes", "evaluation_seed", "majority_ties"), (),
    )
    old = read(ROOT / "data" / "larger_rings" / "common_pool_summary.csv")
    new = read(ROOT / "outputs" / "larger_rings" / "common_pool_summary_recomputed.csv")
    report["large_ring_common_pool_summary"] = compare_rows(
        "large-ring common-pool summary", old, new,
        lambda r: (int(r["n"]), int(r["a"]), int(r["m"]), int(r["T"])),
        ("candidate_placements", "candidate_actions", "evaluation_seed", "evaluation_episodes",
         "majority_argmax", "wpef_argmax"),
        ("majority_candidate_max", "majority_lower", "majority_upper", "wpef_candidate_max",
         "wpef_lower", "wpef_upper", "reported_hoeffding_half_width"),
    )
    report["overall"] = "PASS" if all(item["status"] == "PASS" for item in report.values()) else "FAIL"
    target = ROOT / "outputs" / "reproduction_comparison.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["overall"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
