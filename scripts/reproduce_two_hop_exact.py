"""Recompute the exact randomized finite-risk curves for the five-node case."""
from __future__ import annotations

import csv
from pathlib import Path

from src.exact_risk import randomized_minimax


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "two_hop" / "exact_information_risks.csv"
OUTPUT = ROOT / "outputs" / "tables" / "two_hop_exact_risks_recomputed.csv"
REPRESENTATIONS = (("full", "id_full_exact"), ("time", "time_exact"), ("count", "count_exact"))


def main() -> None:
    with INPUT.open(encoding="utf-8", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    if len(source_rows) != 325:
        raise AssertionError(f"expected 325 stored p-grid rows; found {len(source_rows)}")
    rows = []
    for source in source_rows:
        p = float(source["p"])
        result = {
            "p": p,
            "q": int(source["q"]),
            "m": int(source["m"]),
            "T": int(source["T"]),
            "detector_type": "randomized",
        }
        for representation, key in REPRESENTATIONS:
            value, nominal, actions, records = randomized_minimax(
                n=5, a=1, horizon=2, p=p, budget=1, representation=representation
            )
            result[key] = value
            result[f"{representation}_nominal_budget"] = nominal
            result[f"{representation}_action_count"] = actions
            result[f"{representation}_record_count"] = records
        rows.append(result)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} exact LP rows to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
