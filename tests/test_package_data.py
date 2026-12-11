from __future__ import annotations

import csv
import hashlib
import json
import math
import unittest
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.records import SourceToken, encode_record
from src.stage4_exact_information import time_state_keys


def rows(relative: str):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class PublicDataTests(unittest.TestCase):
    def test_data_sha256_manifest(self):
        manifest_path = ROOT / "data" / "SHA256SUMS.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "data").rglob("*")
            if path.is_file() and path != manifest_path
        }
        self.assertEqual(set(manifest), expected)
        for relative, digest in manifest.items():
            self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest)

    def test_authenticated_source_dedup_and_record_encoders(self):
        tokens = [
            SourceToken(2, 0, 2),
            SourceToken(1, 1, 2),
            SourceToken(1, 1, 1),  # duplicate: retain its first arrival
        ]
        sources = (1, 2, 3)
        self.assertEqual(encode_record("count", 1, tokens, sources, 2), (1, 1, 1, 1, 2))
        self.assertEqual(encode_record("id", 1, tokens, sources, 2), (1, 1, 2, 0, 2))
        self.assertEqual(encode_record("time", 1, tokens, sources, 2), (1, 1, 1, 0, 0, 1, 2))
        self.assertEqual(encode_record("full", 1, tokens, sources, 2), (1, 1, 1, 2, 2, 0, -1, 2))

    def test_time_record_counts_absolute_arrival_rounds(self):
        import numpy as np

        labels = np.asarray([[1, 1, 0, 1, 0]], dtype=np.int8)
        arrived = np.zeros((1, 3, 5), dtype=bool)
        arrived[0, 0, 0] = True
        arrived[0, 1, 1] = True
        arrived[0, 2, 1] = True
        arrived[0, 2, 2] = True
        arrived[0, 2, 3] = True
        self.assertEqual(time_state_keys(5, 1, labels, arrived, 2), [(1, 1, 1, 0, 1, 1, 2)])

    def test_action_counts_are_enumerated(self):
        checks = json.loads((ROOT / "data" / "action_count_checks.json").read_text(encoding="utf-8"))
        for q, expected in ((3, 169), (4, 289)):
            n = 2 * q + 1
            nonempty_placements = sum(math.comb(n - 1, size) for size in (1, 2))
            self.assertEqual(8 * nonempty_placements + 1, expected)
        self.assertEqual(checks["two_hop_q3_m2"]["total_actions"], 169)
        self.assertEqual(checks["two_hop_q4_m2"]["total_actions"], 289)
        self.assertEqual(8 * (math.comb(10, 1) + math.comb(10, 2)), checks["R11_2_m2"]["nonempty_actions"])
        self.assertEqual(checks["R11_2_m2"]["total_actions_including_clean"], 441)

    def test_small_ring_grid_has_all_216_unique_records(self):
        data = rows("data/small_rings/minimax_grid.csv")
        keys = {(int(r["n"]), int(r["a"]), int(r["m"]), int(r["T"]), round(100 * float(r["p"]))) for r in data}
        self.assertEqual(len(data), 216)
        self.assertEqual(len(keys), 216)
        for row in data:
            for prefix in ("V_C_D", "V_I_D"):
                lower, upper = Fraction(row[f"{prefix}_lower"]), Fraction(row[f"{prefix}_upper"])
                self.assertLessEqual(lower, upper)
                self.assertTrue(row[f"{prefix}_status"])
        intervals = rows("data/small_rings/full_grid_intervals.csv")
        self.assertEqual(len(intervals), 216)
        self.assertTrue(any(r["local_recheck_status"] == "not_run" for r in intervals))

    def test_conditional_certificate_pair_counts(self):
        pairs = rows("data/conditional_certificate/certificate_pairs.csv")
        self.assertEqual(len(pairs), 452)
        totals = defaultdict(int)
        for row in pairs:
            totals[int(row["r"])] += 1
            self.assertEqual(row["wpef_erasure_rule"], "deadline_missing_only")
            self.assertLessEqual(float(row["conditional_risk"]), float(row["certificate"]) + 1e-9)
        self.assertEqual(dict(totals), {0: 220, 1: 86, 2: 146})

    def test_larger_ring_seeds_and_integer_counts_are_present(self):
        manifest = json.loads((ROOT / "data" / "larger_rings" / "run_manifest.json").read_text(encoding="utf-8"))
        evaluation = rows("data/larger_rings/selected_evaluation.csv")
        selection = rows("data/larger_rings/selection_action_counts.csv")
        self.assertEqual(len(manifest["configurations"]), 36)
        self.assertEqual(len(evaluation), 72)
        self.assertEqual(len(selection), 7920)
        for row in evaluation:
            self.assertIn("selection_seed", row)
            self.assertIn("evaluation_seed", row)
            self.assertEqual(int(row["evaluation_errors"]) / int(row["evaluation_episodes"]), float(row["evaluation_risk"]))
            self.assertEqual(int(row["selection_episodes"]), 2000)
            self.assertEqual(int(row["evaluation_episodes"]), 20000)
        common = rows("data/larger_rings/common_pool_summary.csv")
        common_actions = rows("data/larger_rings/common_pool_action_counts.csv")
        self.assertEqual(len(common), 12)
        self.assertEqual(len(common_actions), 984)


if __name__ == "__main__":
    unittest.main()
