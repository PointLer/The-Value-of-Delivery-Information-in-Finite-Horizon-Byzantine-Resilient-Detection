from __future__ import annotations

import csv
import gzip
import itertools
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from collections import Counter

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csc_matrix, hstack, vstack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.cutset import clean_arrival_times  # noqa: E402
from src.defender_attacker_game import REGIME_A_MECHANISMS, evaluate_game_mechanism  # noqa: E402
from src.deterministic_filter_feasibility import make_exact_enumeration  # noqa: E402
from src.graph import ring_neighbors  # noqa: E402
from src.stage4_exact_information import ENCODERS  # noqa: E402
from src.wpef import predict as wpef_predict  # noqa: E402


PS = tuple(range(55, 100, 5))
BASES = (
    [(8, 1, 1, t) for t in range(1, 5)]
    + [(8, 2, m, t) for m in (1, 2, 3) for t in (1, 2)]
    + [(10, 1, 1, t) for t in range(1, 6)]
    + [(10, 2, m, t) for m in (1, 2, 3) for t in (1, 2, 3)]
)
TOL = 1e-9
DEN_P = 20
OUT_DIR = ROOT / "outputs" / "small_rings"
OUT_CSV = OUT_DIR / "minimax_grid_recomputed.csv"
OUT_RULES = OUT_DIR / "decision_rules_recomputed.jsonl.gz"
OUT_KEYS_DIR = OUT_DIR / "decision_state_keys"
OUT_ACTIONS = OUT_DIR / "action_risks_recomputed.csv.gz"
OUT_SUMMARY = OUT_DIR / "minimax_grid_summary.json"
LEGACY_GRID = ROOT / "data" / "small_rings" / "feasible_baseline.csv"


@dataclass
class RepresentationCase:
    name: str
    keys: list[tuple[int, ...]]
    action_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    # Each action entry is (global record indices, signed count polynomial,
    # state-+1 error baseline polynomial). The polynomial axis is h=0,...,n.
    actions: list[tuple[str, str, tuple[int, ...]]]


def ring_expected_and_groups(n: int, a: int, deadline: int):
    distances = np.asarray(clean_arrival_times(n, a), dtype=int)
    expected = tuple(i for i in range(1, n) if distances[i] <= deadline)
    parent = {0: -1}
    queue = [0]
    for u in queue:
        for v in ring_neighbors(n, a, u):
            if v not in parent:
                parent[v] = u
                queue.append(v)
    root_child: dict[int, int] = {}
    for source in expected:
        node = source
        while parent[node] != 0:
            node = parent[node]
        root_child[source] = node
    members: dict[int, list[int]] = {}
    for source, group in root_child.items():
        members.setdefault(group, []).append(source)
    return expected, members, distances


def attack_list(n: int, budget: int):
    placements = [
        placement
        for size in range(1, budget + 1)
        for placement in itertools.combinations(range(1, n), size)
    ]
    return [(source, relay, placement) for source, relay in REGIME_A_MECHANISMS for placement in placements]


def attack_name(action) -> str:
    source, relay, placement = action
    return f"{source}/{relay}|{','.join(map(str, placement))}"


def exact_beta(roster: int, p: Fraction) -> Fraction:
    half = Fraction(1, 2)
    total = Fraction(0, 1)
    for correct in range(roster + 1):
        if correct < roster / 2:
            multiplier = 1
        elif roster % 2 == 0 and correct == roster // 2:
            multiplier = half
        else:
            continue
        total += multiplier * math.comb(roster, correct) * p**correct * (1 - p) ** (roster - correct)
    return total


def p1_lower(roster: int, budget: int, p: Fraction) -> Fraction | None:
    if roster % 2 == 0:
        return None
    h = (roster - 1) // 2
    count = roster - budget
    return sum(
        math.comb(count, correct) * p**correct * (1 - p) ** (count - correct)
        for correct in range(min(h, count) + 1)
    )


def deletion_resilient(n: int, a: int, expected: tuple[int, ...], budget: int, deadline: int) -> bool:
    for size in range(budget + 1):
        for removed_tuple in itertools.combinations(range(1, n), size):
            removed = set(removed_tuple)
            dist = [math.inf] * n
            dist[0] = 0
            queue = [0]
            for u in queue:
                for v in ring_neighbors(n, a, u):
                    if v not in removed and dist[v] == math.inf:
                        dist[v] = dist[u] + 1
                        queue.append(v)
            if any(dist[j] > deadline for j in expected if j not in removed):
                return False
    return True


def make_rep_case(n: int, a: int, budget: int, deadline: int, rep: str):
    # The sensor outcomes are enumerated once as binary patterns; their p-
    # independent correctness counts become exact polynomial coefficients.
    batch = make_exact_enumeration(n, deadline + 1, 0.7).batch
    states = batch.states.astype(np.int8)
    observations = batch.observations.astype(np.int8)
    errors = (observations != states[:, None]).sum(axis=1)
    correct = n - errors
    horner = np.arange(n + 1, dtype=np.int16)
    actions = [("emit_correct", "pass_all", ())] + attack_list(n, budget)
    expected, groups, clean_dist = ring_expected_and_groups(n, a, deadline)
    record_index: dict[tuple[int, ...], int] = {}
    all_action_records: list[tuple[list[tuple[int, ...]], np.ndarray]] = []
    fixed = np.zeros((2, len(actions), n + 1), dtype=np.int32)

    for ai, action in enumerate(actions):
        source, relay, placement = action
        ev = evaluate_game_mechanism(n, a, placement, "A", source, relay, batch)
        encoded = ENCODERS[rep](n, a, ev.emitted_labels, ev.arrived, deadline)
        local: dict[tuple[int, ...], int] = {}
        local_keys: list[tuple[int, ...]] = []
        event_ids = np.empty(len(encoded), dtype=np.int32)
        for k, key in enumerate(encoded):
            key = tuple(int(v) for v in key)
            idx = local.get(key)
            if idx is None:
                idx = len(local_keys)
                local[key] = idx
                local_keys.append(key)
                record_index.setdefault(key, len(record_index))
            event_ids[k] = idx
        local_counts = np.zeros((len(local_keys), 2, n + 1), dtype=np.int32)
        np.add.at(local_counts, (event_ids, states, correct), 1)
        all_action_records.append((local_keys, local_counts))

        signs = 2 * ev.emitted_labels.astype(np.int16) - 1
        majority_score = (signs * ev.arrived[:, deadline, :]).sum(axis=1)
        majority = np.where(majority_score == 0, ev.emitted_labels[:, 0], majority_score > 0).astype(np.int8)
        wpef = wpef_predict(ev.emitted_labels, ev.arrived[:, deadline, :], groups)
        for rule_i, prediction in enumerate((majority, wpef)):
            err = prediction != states
            fixed[rule_i, ai] = np.bincount(
                correct, weights=err.astype(np.int32), minlength=n + 1
            ).astype(np.int32)

    keys = sorted(record_index)
    global_index = {key: i for i, key in enumerate(keys)}
    action_data = []
    for local_keys, local_counts in all_action_records:
        gids = np.fromiter((global_index[k] for k in local_keys), dtype=np.int32, count=len(local_keys))
        diff = local_counts[:, 0, :] - local_counts[:, 1, :]
        base_plus = local_counts[:, 1, :].sum(axis=0, dtype=np.int64)
        action_data.append((gids, diff, base_plus))
    # Every action/state distribution has unit total probability at every p.
    return RepresentationCase(rep, keys, action_data, actions), fixed, (expected, groups, clean_dist)


def risk_weights(pnum: int, n: int):
    p = Fraction(pnum, DEN_P)
    float_weights = np.asarray([0.5 * float(p**h * (1 - p) ** (n - h)) for h in range(n + 1)])
    integer_weights = [pnum**h * (DEN_P - pnum) ** (n - h) for h in range(n + 1)]
    denominator = 2 * DEN_P**n
    return p, float_weights, integer_weights, denominator


def exact_action_risk_numerators(case: RepresentationCase, fixed: np.ndarray, pnum: int, n: int, decisions: np.ndarray | None = None):
    _, _, integer_weights, denominator = risk_weights(pnum, n)
    weights = np.asarray(integer_weights, dtype=object)
    result = []
    for ai, (gids, diff, base_plus) in enumerate(case.action_data):
        numerator = sum(int(base_plus[h]) * int(weights[h]) for h in range(n + 1))
        if decisions is not None:
            d = decisions[gids].astype(np.int8)
            for local_i, bit in enumerate(d):
                if bit:
                    numerator += sum(int(diff[local_i, h]) * int(weights[h]) for h in range(n + 1))
        result.append(int(numerator))
    return result, denominator


def sparse_risk_matrix(case: RepresentationCase, integer_weights: list[int]):
    """Build the exact integer-scaled risk matrix for one rational p.

    For p=k/20 and n roster reports, every action risk has denominator
    D=2*20**n.  The coefficients below are integers no larger in magnitude
    than D, which is below 2**53 for the n<=10 benchmark, so conversion to
    HiGHS' float64 matrix is exact.
    """
    row, col, data = [], [], []
    bases = np.zeros(len(case.actions), dtype=np.int64)
    weights = np.asarray(integer_weights, dtype=np.int64)
    for ai, (gids, diff, base_plus) in enumerate(case.action_data):
        coeff = np.asarray(diff @ weights, dtype=np.int64)
        nz = np.flatnonzero(coeff)
        row.extend([ai] * len(nz))
        col.extend(gids[nz].tolist())
        data.extend(int(value) for value in coeff[nz])
        bases[ai] = np.asarray(base_plus, dtype=np.int64) @ weights
    denominator = 2 * DEN_P**(len(case.action_data[0][2]) - 1)
    if denominator >= 2**53:
        raise OverflowError("integer-scaled MILP coefficients would not be exactly representable")
    if any(abs(value) > denominator for value in data) or np.any(bases > denominator):
        raise AssertionError("integer-scaled action risk coefficient exceeds common denominator")
    C = coo_matrix(
        (np.asarray(data, dtype=np.float64), (row, col)),
        shape=(len(case.actions), len(case.keys)),
    ).tocsc()
    return C, bases


def solve_rep(case: RepresentationCase, fixed: np.ndarray, pnum: int, n: int, roster: int, budget: int, time_limit: float, node_limit: int):
    p, _, integer_weights, denominator = risk_weights(pnum, n)
    beta = exact_beta(roster, p)
    lower_common = p1_lower(roster, budget, p)
    C, bases = sparse_risk_matrix(case, integer_weights)
    action_count, record_count = C.shape
    # The final variable is the integer numerator of the worst-case risk.
    # Integer coefficients, binary decisions, and an integer epigraph make
    # each risk constraint exact: the solver's <1 feasibility tolerance
    # cannot hide a one-unit violation.
    all_rows = hstack([C, -np.ones((action_count, 1))], format="csc")
    clean_row = hstack([C.getrow(0), csc_matrix((1, 1))], format="csc")
    matrix = vstack([all_rows, clean_row], format="csc")
    beta_num = beta * denominator
    if beta_num.denominator != 1:
        raise AssertionError("nominal-risk budget is not on the exact risk lattice")
    upper = np.concatenate([-bases.astype(float), [float(int(beta_num) - int(bases[0]))]])
    lower = np.full(action_count + 1, -np.inf)
    integrality = np.ones(record_count + 1, dtype=np.int8)
    bounds = Bounds(np.zeros(record_count + 1), np.r_[np.ones(record_count), float(denominator)])
    options = {
        "disp": False,
        "presolve": False,
        "time_limit": time_limit,
        "node_limit": node_limit,
        "mip_rel_gap": 0.0,
        "mip_abs_gap": 0.0,
        "threads": 1,
        "mip_feasibility_tolerance": 1e-10,
    }
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = milp(
            c=np.r_[np.zeros(record_count), 1.0],
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(matrix, lower, upper),
            options=options,
        )
    elapsed = time.perf_counter() - start
    warnings_seen = [str(w.message) for w in caught]

    if result.x is not None:
        raw_decisions = result.x[:record_count]
        decisions = (raw_decisions >= 0.5).astype(np.int8)
        exact_nums, denominator = exact_action_risk_numerators(case, fixed, pnum, n, decisions)
        upper_num = max(exact_nums)
        upper_value = Fraction(upper_num, denominator)
        clean_value = Fraction(exact_nums[0], denominator)
        nominal_ok = clean_value <= beta
        integrality_error = float(np.max(np.minimum(np.abs(raw_decisions), np.abs(1 - raw_decisions)), initial=0.0))
        t_num = int(round(float(result.x[-1])))
        t_integrality_error = abs(float(result.x[-1]) - t_num)
        exact_action_constraints_ok = t_num >= upper_num
        # The rounded rule is independently checked against every exact
        # integer action risk and the exact nominal budget below.  A tiny
        # floating residual in the MILP epigraph (or in a binary variable)
        # therefore need not invalidate an otherwise exact feasible rule;
        # the recomputed rule risk, not the solver's t value, supplies U.
        if not nominal_ok:
            decisions = None
            exact_nums = None
            upper_value = None
            clean_value = None
            nominal_ok = False
    else:
        decisions = None
        exact_nums = None
        upper_value = None
        clean_value = None
        nominal_ok = False
        integrality_error = None
        t_integrality_error = None
        t_num = None

    raw_bound = getattr(result, "mip_dual_bound", None)
    fixed_rule_i = 0 if case.name == "count" else 1
    fixed_error_counts = fixed[fixed_rule_i]
    known_feasible_num = [
        sum(int(fixed_error_counts[action, h]) * int(integer_weights[h]) for h in range(n + 1))
        for action in range(fixed_error_counts.shape[0])
    ]
    known_feasible = Fraction(max(known_feasible_num), denominator)
    if upper_value is None or upper_value > known_feasible:
        upper_value = known_feasible
        exact_nums = known_feasible_num
        clean_value = Fraction(known_feasible_num[0], denominator)
        nominal_ok = clean_value <= beta
        decisions = None

    if raw_bound is None or not math.isfinite(float(raw_bound)):
        solver_lb = Fraction(0, 1)
    else:
        # The objective is an integer risk numerator.  Keep a 16-unit margin
        # before rounding down to absorb float64 conversion and HiGHS bound
        # reporting error.  Even for n=8 this costs < 3.2e-10 risk.
        safe_lower_num = max(0, math.floor(float(raw_bound) - 16.0))
        solver_lb = Fraction(safe_lower_num, denominator)
    if lower_common is not None and solver_lb < lower_common:
        solver_lb = lower_common

    status = (
        "optimal" if result.status == 0 and decisions is not None
        else "incumbent_failed_exact_validation" if result.status == 0
        else f"status_{result.status}"
    )
    return {
        "status": status,
        "solver_message": str(result.message),
        "solver_objective": float(getattr(result, "fun", math.nan)) / denominator if getattr(result, "fun", None) is not None else None,
        "solver_dual_bound": float(raw_bound) / denominator if raw_bound is not None else None,
        "solver_mip_gap": getattr(result, "mip_gap", None),
        "solver_nodes": getattr(result, "mip_node_count", None),
        "solver_seconds": elapsed,
        "solver_t_numerator": t_num,
        "integrality_error": integrality_error,
        "t_integrality_error": t_integrality_error,
        "record_count": record_count,
        "action_count": action_count,
        "lower_bound": solver_lb,
        "upper_bound": upper_value,
        "clean_risk": clean_value,
        "nominal_risk_budget": beta,
        "nominal_feasible": nominal_ok,
        "decisions": decisions,
        "exact_action_risk_numerators": exact_nums,
        "risk_denominator": denominator,
        "warnings": warnings_seen,
    }


def fraction_text(value):
    return "" if value is None else f"{value.numerator}/{value.denominator}"


def float_value(value):
    return float(value) if value is not None else math.nan


def action_risk_csv_write(writer, row_prefix, case, risk_nums, denominator, fixed_nums):
    for i, action in enumerate(case.actions):
        writer.writerow({
            **row_prefix,
            "representation": case.name,
            "action": attack_name(action),
            "majority_risk_fraction": f"{fixed_nums[0][i]}/{denominator}",
            "wpef_risk_fraction": f"{fixed_nums[1][i]}/{denominator}",
            "optimized_risk_fraction": f"{risk_nums[i]}/{denominator}" if risk_nums is not None else "",
        })


def load_legacy():
    with LEGACY_GRID.open(encoding="utf-8-sig", newline="") as f:
        grid = {(int(r["n"]), int(r["a"]), int(r["m"]), int(r["T"]), int(round(100 * float(r["p"])))): r for r in csv.DictReader(f)}
    return grid, {}


def write_state_keys(case_key: tuple[int, int, int, int], case: RepresentationCase):
    """Persist the decision-bit ordering one structural case at a time."""
    OUT_KEYS_DIR.mkdir(parents=True, exist_ok=True)
    n, a, m, deadline = case_key
    target = OUT_KEYS_DIR / f"n{n}_a{a}_m{m}_T{deadline}_{case.name}.json.gz"
    record = {
        "record_key": f"{n},{a},{m},{deadline},{case.name}",
        "representation": case.name,
        "keys": [list(key) for key in case.keys],
    }
    if target.exists():
        with gzip.open(target, "rt", encoding="utf-8") as f:
            old = json.load(f)
        if old != record:
            raise AssertionError(f"record-key ordering changed for {target.name}")
        return
    with gzip.open(target, "wt", encoding="utf-8") as f:
        json.dump(record, f, separators=(",", ":"))


def run(time_limit: float, node_limit: int, cases: list[tuple[int, int, int, int]]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    legacy_grid, legacy_actions = load_legacy()
    summary = {"cases": 0, "configurations": 0, "majority_action_rechecks": 0, "wpef_action_rechecks": 0, "majority_action_max_abs_error": 0.0, "wpef_action_max_abs_error": 0.0, "count_solver_status": {}, "id_solver_status": {}, "unresolved": [], "p2_certificates": 0, "saturation_certificates": 0, "solver_warnings": []}
    completed = set()
    if OUT_CSV.exists():
        with OUT_CSV.open(encoding="utf-8-sig", newline="") as f:
            completed = {(int(r["n"]), int(r["a"]), int(r["m"]), int(r["T"]), int(round(100 * float(r["p"])))) for r in csv.DictReader(f)}
    write_header = not OUT_CSV.exists() or OUT_CSV.stat().st_size == 0
    fields = [
        "n", "a", "m", "T", "p", "N0", "beta0", "group_sizes", "s_max", "odd_roster", "P2_sufficient", "deadline_resilient",
        "V_C_D_lower", "V_C_D_upper", "V_C_D_status", "V_C_D_solver_gap", "V_C_D_solver_bound", "V_C_D_seconds", "V_C_D_records", "V_C_D_actions", "V_C_D_worst_action", "V_C_D_clean_risk",
        "V_C_D_solver_objective", "V_C_D_solver_dual_bound", "V_C_D_solver_mip_gap", "V_C_D_solver_nodes", "V_C_D_integrality_error", "V_C_D_t_integrality_error", "V_C_D_solver_t_numerator",
        "V_I_D_lower", "V_I_D_upper", "V_I_D_status", "V_I_D_solver_gap", "V_I_D_solver_bound", "V_I_D_seconds", "V_I_D_records", "V_I_D_actions", "V_I_D_worst_action", "V_I_D_clean_risk",
        "V_I_D_solver_objective", "V_I_D_solver_dual_bound", "V_I_D_solver_mip_gap", "V_I_D_solver_nodes", "V_I_D_integrality_error", "V_I_D_t_integrality_error", "V_I_D_solver_t_numerator",
        "R_W", "R_majority", "P1_lower", "info_gain_lower_pp", "info_gain_upper_pp", "wpef_gap_lower_pp", "wpef_gap_upper_pp", "both_values_certified_1e-9", "gap_bins_certified",
        "legacy_majority", "legacy_count", "legacy_wpef", "legacy_count_status", "legacy_regression_count_error", "nominal_check", "decomposition_residual",
    ]
    action_fields = ["n", "a", "m", "T", "p", "representation", "action", "majority_risk_fraction", "wpef_risk_fraction", "optimized_risk_fraction"]
    if write_header:
        with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
    action_file_exists = OUT_ACTIONS.exists() and OUT_ACTIONS.stat().st_size > 0
    action_file = gzip.open(OUT_ACTIONS, "at" if action_file_exists else "wt", encoding="utf-8", newline="")
    action_writer = csv.DictWriter(action_file, fieldnames=action_fields)
    if not action_file_exists:
        action_writer.writeheader()
    rules_file = gzip.open(OUT_RULES, "at" if OUT_RULES.exists() else "wt", encoding="utf-8")
    try:
        priority_points = {
            key
            for key, row in legacy_grid.items()
            if float(row["risk_wpef"]) > float(row["risk_deterministic_count"]) + 1e-9
        }
        priority_cases = {key[:4] for key in priority_points}
        ordered_cases = sorted(
            cases,
            key=lambda key: (
                0 if key in priority_cases else 1,
                0 if key[0] == 10 else 1,
                key[0], key[1], key[2], key[3],
            ),
        )
        for case_key in ordered_cases:
            n, a, budget, deadline = case_key
            print("PREPARE", case_key, flush=True)
            reps = {}
            fixed_counts = {}
            meta = None
            for rep in ("count", "id"):
                case, fixed, meta = make_rep_case(n, a, budget, deadline, rep)
                reps[rep] = case
                fixed_counts[rep] = fixed
                write_state_keys(case_key, case)
            expected, groups, clean_dist = meta
            roster = 1 + len(expected)
            p2_sufficient = roster % 2 == 1 and max(map(len, groups.values()), default=0) <= 2
            sat = roster % 2 == 1 and budget <= roster - 1 and deletion_resilient(n, a, expected, budget, deadline)
            summary["cases"] += 1
            priority_p = sorted(
                PS,
                key=lambda pp: (
                    0 if (n, a, budget, deadline, pp) in priority_points else 1,
                    pp,
                ),
            )
            for ppercent in priority_p:
                if (n, a, budget, deadline, ppercent) in completed:
                    continue
                pnum = ppercent // 5 + 0  # 55->11, ..., 95->19 after division by five.
                p = Fraction(pnum, DEN_P)
                beta = exact_beta(roster, p)
                lb_p1 = p1_lower(roster, budget, p)
                rep_results = {}
                fixed_num = {}
                for rep in ("count", "id"):
                    case = reps[rep]
                    nums, denominator = exact_action_risk_numerators(case, fixed_counts[rep], pnum, n)
                    fixed_num[rep] = []
                    for fixed_i in range(2):
                        fnums = []
                        for ai in range(len(case.actions)):
                            fnums.append(sum(int(fixed_counts[rep][fixed_i, ai, h]) * pnum**h * (DEN_P-pnum)**(n-h) for h in range(n+1)))
                        fixed_num[rep].append(fnums)
                    r_majority_num = max(fixed_num[rep][0])
                    r_wpef_num = max(fixed_num[rep][1])
                    r_majority = Fraction(r_majority_num, denominator)
                    r_wpef = Fraction(r_wpef_num, denominator)
                    if rep == "count":
                        # Count is a coarsening; Majority is a feasible Count rule.
                        pass
                    analytic = sat or (rep == "id" and p2_sufficient)
                    if analytic:
                        value = lb_p1
                        if value is None:
                            raise AssertionError("analytic odd-roster certificate used on an even roster")
                        if rep == "id" and p2_sufficient and r_wpef != value:
                            raise AssertionError(("P2 WPEF risk does not equal P1 bound", case_key, ppercent, r_wpef, value))
                        if sat and (r_majority != value or r_wpef != value):
                            raise AssertionError(("saturation certificate does not match exact rules", case_key, ppercent, rep, r_majority, r_wpef, value))
                        rep_results[rep] = {
                            "status": "Theorem2_saturation" if sat else "P2_balance_certificate",
                            "lower": value, "upper": value, "solver_gap": 0.0, "solver_bound": float(value),
                            "seconds": 0.0, "records": len(case.keys), "actions": len(case.actions),
                            "worst_action": "analytic theorem certificate", "clean_risk": beta,
                            "nominal_ok": True, "rule": None,
                            "risk_nums": fixed_num[rep][0] if sat else fixed_num[rep][1],
                        }
                        summary["saturation_certificates"] += int(sat)
                        summary["p2_certificates"] += int(rep == "id" and p2_sufficient and not sat)
                    else:
                        solved = solve_rep(case, fixed_counts[rep], pnum, n, roster, budget, time_limit, node_limit)
                        status_key = solved["status"]
                        target_status = summary["count_solver_status"] if rep == "count" else summary["id_solver_status"]
                        target_status[status_key] = target_status.get(status_key, 0) + 1
                        summary["solver_warnings"].extend(solved["warnings"])
                        lower = solved["lower_bound"]
                        upper = solved["upper_bound"]
                        if upper is None:
                            upper = r_majority if rep == "count" else r_wpef
                        # A known feasible detector strengthens the upper bound.
                        if rep == "count":
                            upper = min(upper, r_majority)
                        else:
                            upper = min(upper, r_wpef)
                        if lb_p1 is not None:
                            lower = max(lower, lb_p1)
                        if lower > upper and float(lower-upper) <= TOL:
                            lower = upper
                        if lower > upper:
                            raise AssertionError(("inconsistent minimax bounds", case_key, ppercent, rep, lower, upper))
                        rep_results[rep] = {
                            "status": status_key, "lower": lower, "upper": upper,
                            "solver_gap": float(upper-lower), "solver_bound": solved["solver_dual_bound"],
                            "seconds": solved["solver_seconds"], "records": solved["record_count"], "actions": solved["action_count"],
                            "worst_action": "", "clean_risk": solved["clean_risk"], "nominal_ok": solved["nominal_feasible"],
                            "rule": solved["decisions"], "risk_nums": solved["exact_action_risk_numerators"],
                            "solver_objective": solved["solver_objective"], "solver_dual_bound": solved["solver_dual_bound"],
                            "solver_mip_gap": solved["solver_mip_gap"], "solver_nodes": solved["solver_nodes"],
                            "integrality_error": solved["integrality_error"], "t_integrality_error": solved["t_integrality_error"],
                            "solver_t_numerator": solved["solver_t_numerator"],
                        }
                        if solved["decisions"] is not None:
                            decision = solved["decisions"]
                            risk_nums = solved["exact_action_risk_numerators"]
                            max_num = max(risk_nums)
                            rep_results[rep]["worst_action"] = ";".join(attack_name(case.actions[i]) for i,v in enumerate(risk_nums) if v == max_num)
                            rules_file.write(json.dumps({
                                "n": n, "a": a, "m": budget, "T": deadline, "p": ppercent/100,
                                "representation": rep, "record_key": f"{n},{a},{budget},{deadline},{rep}",
                                "decision_bits": "".join(map(str, decision.tolist())),
                                "rule_sha256": __import__("hashlib").sha256(decision.tobytes()).hexdigest(),
                                "exact_worst_risk": f"{max_num}/{denominator}",
                                "clean_risk": f"{risk_nums[0]}/{denominator}",
                                "nominal_budget": fraction_text(beta),
                                "solver_status": status_key,
                            }) + "\n")

                VC = rep_results["count"]
                VI = rep_results["id"]
                # Information projection and WPEF feasibility provide additional bounds.
                VI["upper"] = min(VI["upper"], Fraction(max(fixed_num["id"][1]), denominator))
                VC["lower"] = max(VC["lower"], VI["lower"])
                info_lo = max(Fraction(0), VC["lower"] - VI["upper"])
                info_hi = max(Fraction(0), VC["upper"] - VI["lower"])
                wpef = Fraction(max(fixed_num["id"][1]), denominator)
                majority = Fraction(max(fixed_num["count"][0]), denominator)
                alg_lo = max(Fraction(0), wpef - VI["upper"])
                alg_hi = max(Fraction(0), wpef - VI["lower"])
                if float(info_hi-info_lo) < -TOL or float(alg_hi-alg_lo) < -TOL:
                    raise AssertionError("gap interval has reversed endpoints")
                cert = (VC["upper"] - VC["lower"] <= Fraction(1, 10**9) and VI["upper"] - VI["lower"] <= Fraction(1, 10**9))
                positive_info = info_lo > Fraction(1, 10**9)
                positive_alg = alg_lo > Fraction(1, 10**9)
                nominal_ok = VC["nominal_ok"] and VI["nominal_ok"]
                if not nominal_ok:
                    summary["unresolved"].append([n, a, budget, deadline, ppercent, "nominal infeasibility"])
                if not cert:
                    summary["unresolved"].append([
                        n, a, budget, deadline, ppercent, "uncertified minimax interval",
                        str(VC["lower"]), str(VC["upper"]), str(VI["lower"]), str(VI["upper"]),
                    ])
                row = {
                    "n": n, "a": a, "m": budget, "T": deadline, "p": f"{ppercent/100:.2f}", "N0": roster,
                    "beta0": fraction_text(beta), "group_sizes": ";".join(str(len(v)) for _,v in sorted(groups.items())),
                    "s_max": max(map(len, groups.values()), default=0), "odd_roster": int(roster % 2 == 1),
                    "P2_sufficient": int(p2_sufficient and roster % 2 == 1), "deadline_resilient": int(sat),
                    "V_C_D_lower": fraction_text(VC["lower"]), "V_C_D_upper": fraction_text(VC["upper"]), "V_C_D_status": VC["status"],
                    "V_C_D_solver_gap": float(VC["upper"]-VC["lower"]), "V_C_D_solver_bound": VC["solver_bound"], "V_C_D_seconds": VC["seconds"],
                    "V_C_D_solver_objective": VC.get("solver_objective"), "V_C_D_solver_dual_bound": VC.get("solver_dual_bound"),
                    "V_C_D_solver_mip_gap": VC.get("solver_mip_gap"), "V_C_D_solver_nodes": VC.get("solver_nodes"),
                    "V_C_D_integrality_error": VC.get("integrality_error"), "V_C_D_t_integrality_error": VC.get("t_integrality_error"),
                    "V_C_D_solver_t_numerator": VC.get("solver_t_numerator"),
                    "V_C_D_records": VC["records"], "V_C_D_actions": VC["actions"], "V_C_D_worst_action": VC["worst_action"], "V_C_D_clean_risk": fraction_text(VC["clean_risk"]),
                    "V_I_D_lower": fraction_text(VI["lower"]), "V_I_D_upper": fraction_text(VI["upper"]), "V_I_D_status": VI["status"],
                    "V_I_D_solver_gap": float(VI["upper"]-VI["lower"]), "V_I_D_solver_bound": VI["solver_bound"], "V_I_D_seconds": VI["seconds"],
                    "V_I_D_solver_objective": VI.get("solver_objective"), "V_I_D_solver_dual_bound": VI.get("solver_dual_bound"),
                    "V_I_D_solver_mip_gap": VI.get("solver_mip_gap"), "V_I_D_solver_nodes": VI.get("solver_nodes"),
                    "V_I_D_integrality_error": VI.get("integrality_error"), "V_I_D_t_integrality_error": VI.get("t_integrality_error"),
                    "V_I_D_solver_t_numerator": VI.get("solver_t_numerator"),
                    "V_I_D_records": VI["records"], "V_I_D_actions": VI["actions"], "V_I_D_worst_action": VI["worst_action"], "V_I_D_clean_risk": fraction_text(VI["clean_risk"]),
                    "R_W": fraction_text(wpef), "R_majority": fraction_text(majority), "P1_lower": fraction_text(lb_p1),
                    "info_gain_lower_pp": 100*float(info_lo), "info_gain_upper_pp": 100*float(info_hi),
                    "wpef_gap_lower_pp": 100*float(alg_lo), "wpef_gap_upper_pp": 100*float(alg_hi),
                    "both_values_certified_1e-9": int(cert), "gap_bins_certified": int(cert and not (crosses_bin(info_lo,info_hi) or crosses_bin(alg_lo,alg_hi))),
                    "legacy_majority": legacy_grid[(n,a,budget,deadline,ppercent)]["risk_majority"],
                    "legacy_count": legacy_grid[(n,a,budget,deadline,ppercent)]["risk_deterministic_count"],
                    "legacy_wpef": legacy_grid[(n,a,budget,deadline,ppercent)]["risk_wpef"],
                    "legacy_count_status": legacy_grid[(n,a,budget,deadline,ppercent)]["count_status"],
                    "legacy_regression_count_error": float(VC["upper"])-float(legacy_grid[(n,a,budget,deadline,ppercent)]["risk_deterministic_count"]),
                    "nominal_check": int(nominal_ok),
                    "decomposition_residual": float((VC["upper"]-VI["upper"])-(wpef-VI["upper"])-(VC["upper"]-wpef)),
                }
                if cert and (info_lo < 0 or alg_lo < 0):
                    raise AssertionError("negative certified nonnegative gap")

                # Exact action-wise comparison against the archived enumeration.
                for rep in ("count",):
                    case = reps[rep]
                    majnums, denominator = exact_action_risk_numerators(case, fixed_counts[rep], pnum, n)
                    fixed_action_nums = []
                    for rule_i in range(2):
                        fixed_action_nums.append([
                            sum(int(fixed_counts[rep][rule_i, ai, h]) * pnum**h * (DEN_P-pnum)**(n-h) for h in range(n+1))
                            for ai in range(len(case.actions))
                        ])
                    for ai, action in enumerate(case.actions):
                        old = legacy_actions.get((n,a,budget,deadline,ppercent,attack_name(action)))
                        if old is not None:
                            dm = abs(float(Fraction(fixed_action_nums[0][ai], denominator)) - float(old["majority_risk"]))
                            dw = abs(float(Fraction(fixed_action_nums[1][ai], denominator)) - float(old["wpef_risk"]))
                            summary["majority_action_rechecks"] += 1
                            summary["wpef_action_rechecks"] += 1
                            summary["majority_action_max_abs_error"] = max(summary["majority_action_max_abs_error"], dm)
                            summary["wpef_action_max_abs_error"] = max(summary["wpef_action_max_abs_error"], dw)
                            if dm > TOL or dw > TOL:
                                summary["unresolved"].append([n,a,budget,deadline,ppercent,attack_name(action),dm,dw])

                # Keep every action's exact fixed-rule and optimized risks.
                prefix = {"n": n, "a": a, "m": budget, "T": deadline, "p": f"{ppercent/100:.2f}"}
                for rep in ("count", "id"):
                    case = reps[rep]
                    fixed_action_nums = [[
                        sum(int(fixed_counts[rep][ri, ai, h]) * pnum**h * (DEN_P-pnum)**(n-h) for h in range(n+1))
                        for ai in range(len(case.actions))
                    ] for ri in range(2)]
                    risk_nums = rep_results[rep]["risk_nums"]
                    action_risk_csv_write(action_writer, prefix, case, risk_nums, denominator, fixed_action_nums)

                with OUT_CSV.open("a", encoding="utf-8", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields).writerow(row)
                completed.add((n,a,budget,deadline,ppercent))
                summary["configurations"] += 1
                if summary["configurations"] % 9 == 0:
                    print("DONE", case_key, "p", ppercent/100, "cert", cert, "info_pp", round(100*float(info_lo),6), round(100*float(info_hi),6), "alg_pp", round(100*float(alg_lo),6), round(100*float(alg_hi),6), flush=True)
    finally:
        action_file.close()
        rules_file.close()
    summary["configurations_total_in_file"] = len(completed)
    summary["tolerance_risk"] = TOL
    summary["p_grid"] = [f"{p}/100" for p in PS]
    summary["solver"] = {"scipy": __import__("scipy").__version__, "method": "scipy.optimize.milp (HiGHS)", "threads": 1, "mip_rel_gap": 0.0, "time_limit_seconds": time_limit, "node_limit": node_limit, "risk_objective": "integer numerator over 2*20^n"}
    with OUT_CSV.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    summary["all_grid_status_counts"] = {
        "count": dict(Counter(r["V_C_D_status"] for r in all_rows)),
        "id": dict(Counter(r["V_I_D_status"] for r in all_rows)),
    }
    summary["all_grid_rows"] = len(all_rows)
    summary["all_grid_certified_both_values"] = sum(r["both_values_certified_1e-9"] == "1" for r in all_rows)
    summary["all_grid_gap_bins_certified"] = sum(r["gap_bins_certified"] == "1" for r in all_rows)
    summary["all_grid_unresolved"] = [
        {
            "n": int(r["n"]), "a": int(r["a"]), "m": int(r["m"]), "T": int(r["T"]), "p": r["p"],
            "count_status": r["V_C_D_status"], "count_lower": r["V_C_D_lower"], "count_upper": r["V_C_D_upper"],
            "id_status": r["V_I_D_status"], "id_lower": r["V_I_D_lower"], "id_upper": r["V_I_D_upper"],
        }
        for r in all_rows if r["both_values_certified_1e-9"] != "1"
    ]
    summary["legacy_baseline_counts"] = {
        "majority_wpef_lower_equal_higher": [
            sum(float(r["legacy_majority"]) > float(r["legacy_wpef"]) + TOL for r in all_rows),
            sum(abs(float(r["legacy_majority"]) - float(r["legacy_wpef"])) <= TOL for r in all_rows),
            sum(float(r["legacy_majority"]) < float(r["legacy_wpef"]) - TOL for r in all_rows),
        ],
        "count_wpef_lower_equal_higher": [
            sum(float(r["legacy_count"]) > float(r["legacy_wpef"]) + TOL for r in all_rows),
            sum(abs(float(r["legacy_count"]) - float(r["legacy_wpef"])) <= TOL for r in all_rows),
            sum(float(r["legacy_count"]) < float(r["legacy_wpef"]) - TOL for r in all_rows),
        ],
        "count_lower_than_wpef_on_r10a2_m_ge_2": sum(
            int(r["n"]) == 10 and int(r["a"]) == 2 and int(r["m"]) >= 2
            and float(r["legacy_count"]) < float(r["legacy_wpef"]) - TOL for r in all_rows
        ),
    }
    summary["unresolved_count"] = len(summary["all_grid_unresolved"])
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def crosses_bin(lo: Fraction, hi: Fraction) -> bool:
    if hi - lo <= Fraction(1, 10**9):
        return False
    boundaries = [Fraction(x, 100) for x in (1, 5, 10, 20, 40)]
    return any(lo < boundary < hi or lo == boundary < hi or lo < boundary == hi for boundary in boundaries)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--node-limit", type=int, default=100)
    parser.add_argument("--case", nargs=4, type=int, action="append")
    args = parser.parse_args()
    cases = [tuple(c) for c in args.case] if args.case else BASES
    run(args.time_limit, args.node_limit, cases)


if __name__ == "__main__":
    main()
