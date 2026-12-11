from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Hashable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

from .defender_attacker_game import GameBatch


@dataclass(frozen=True)
class ExactEnumeration:
    batch: GameBatch
    probabilities: np.ndarray


@dataclass(frozen=True)
class DeterministicSolution:
    decisions: np.ndarray
    state_keys: tuple[Hashable, ...]
    worst_case_error: float
    clean_error: float
    action_risks: np.ndarray
    solver_gap: float


def make_exact_enumeration(n: int, horizon_count: int, p: float) -> ExactEnumeration:
    pattern_numbers = np.arange(1 << n, dtype=np.uint32)
    patterns = (
        (pattern_numbers[:, None] >> np.arange(n, dtype=np.uint32)) & 1
    ).astype(np.int8)
    observations = np.vstack([patterns, patterns])
    states = np.concatenate(
        [
            np.zeros(len(patterns), dtype=np.int8),
            np.ones(len(patterns), dtype=np.int8),
        ]
    )
    correct_counts = (observations == states[:, None]).sum(axis=1)
    probabilities = (
        0.5
        * np.power(p, correct_counts)
        * np.power(1.0 - p, n - correct_counts)
    )
    probabilities /= probabilities.sum()
    tie_labels = np.zeros((len(states), horizon_count), dtype=np.int8)
    return ExactEnumeration(
        batch=GameBatch(
            states=states,
            observations=observations,
            tie_labels=tie_labels,
        ),
        probabilities=probabilities,
    )


def exact_error_from_scores(scores: np.ndarray, states: np.ndarray) -> np.ndarray:
    score_array = np.asarray(scores, dtype=float)
    state_array = np.asarray(states, dtype=np.int8)
    predictions = (score_array > 0.0).astype(np.int8)
    errors = (predictions != state_array).astype(float)
    errors[score_array == 0.0] = 0.5
    return errors


def count_state_keys(
    emitted_labels: np.ndarray,
    arrived: np.ndarray,
    expected_external_count: int,
    horizon: int,
) -> list[tuple[int, int, int, int]]:
    local = emitted_labels[:, 0]
    external_arrived = arrived[:, horizon, 1:]
    external_labels = emitted_labels[:, 1:]
    same = (
        external_arrived & (external_labels == local[:, None])
    ).sum(axis=1)
    opposite = (
        external_arrived & (external_labels != local[:, None])
    ).sum(axis=1)
    missing = expected_external_count - same - opposite
    if np.any(missing < 0):
        raise ValueError("count state violates clean expected reachability")
    return [
        (int(same_value), int(opposite_value), int(missing_value), horizon)
        for same_value, opposite_value, missing_value in zip(same, opposite, missing)
    ]


def full_state_keys(
    emitted_labels: np.ndarray,
    arrived: np.ndarray,
    expected_sources: tuple[int, ...],
    horizon: int,
) -> list[tuple[int, ...]]:
    episode_count = emitted_labels.shape[0]
    first_arrival = np.argmax(arrived, axis=1)
    keys: list[tuple[int, ...]] = []
    for episode in range(episode_count):
        values = [int(emitted_labels[episode, 0])]
        for source in expected_sources:
            if arrived[episode, horizon, source]:
                values.extend(
                    (
                        1,
                        int(emitted_labels[episode, source]),
                        int(first_arrival[episode, source]),
                    )
                )
            else:
                values.extend((0, -1, -1))
        keys.append(tuple(values))
    return keys


class DeterministicRiskBuilder:
    def __init__(self, relative_to_local: bool) -> None:
        self.relative_to_local = relative_to_local
        self._state_index: dict[Hashable, int] = {}
        self._state_keys: list[Hashable] = []
        self._action_constants: list[float] = []
        self._action_coefficients: list[dict[int, float]] = []
        self._clean_constant: float | None = None
        self._clean_coefficients: dict[int, float] | None = None

    def _indices(self, keys: list[Hashable]) -> np.ndarray:
        indices = np.empty(len(keys), dtype=np.int32)
        for row, key in enumerate(keys):
            if key not in self._state_index:
                self._state_index[key] = len(self._state_keys)
                self._state_keys.append(key)
            indices[row] = self._state_index[key]
        return indices

    @property
    def state_count(self) -> int:
        return len(self._state_keys)

    @property
    def action_count(self) -> int:
        return len(self._action_constants)

    def _aggregate(
        self,
        keys: list[Hashable],
        states: np.ndarray,
        local_labels: np.ndarray,
        probabilities: np.ndarray,
    ) -> tuple[float, dict[int, float]]:
        indices = self._indices(keys)
        if self.relative_to_local:
            base_errors = (local_labels != states).astype(float)
        else:
            base_errors = states.astype(float)
        deltas = 1.0 - 2.0 * base_errors
        constant = float(probabilities @ base_errors)
        coefficient_array = np.bincount(
            indices,
            weights=probabilities * deltas,
            minlength=len(self._state_keys),
        )
        coefficients = {
            int(index): float(value)
            for index, value in enumerate(coefficient_array)
            if abs(value) > 1e-15
        }
        return constant, coefficients

    def add_action(
        self,
        keys: list[Hashable],
        states: np.ndarray,
        local_labels: np.ndarray,
        probabilities: np.ndarray,
    ) -> None:
        constant, coefficients = self._aggregate(
            keys, states, local_labels, probabilities
        )
        self._action_constants.append(constant)
        self._action_coefficients.append(coefficients)

    def set_clean(
        self,
        keys: list[Hashable],
        states: np.ndarray,
        local_labels: np.ndarray,
        probabilities: np.ndarray,
    ) -> None:
        self._clean_constant, self._clean_coefficients = self._aggregate(
            keys, states, local_labels, probabilities
        )

    def solve(self, clean_error_limit: float, time_limit: float = 900.0) -> DeterministicSolution:
        if not self._action_constants:
            raise RuntimeError("no attacker actions were added")
        if self._clean_constant is None or self._clean_coefficients is None:
            raise RuntimeError("clean state was not configured")
        state_count = len(self._state_keys)
        variable_count = state_count + 1
        row_indices: list[int] = []
        column_indices: list[int] = []
        values: list[float] = []
        upper_bounds: list[float] = []

        for row, (constant, coefficients) in enumerate(
            zip(self._action_constants, self._action_coefficients)
        ):
            for index, coefficient in coefficients.items():
                row_indices.append(row)
                column_indices.append(index)
                values.append(coefficient)
            row_indices.append(row)
            column_indices.append(state_count)
            values.append(-1.0)
            upper_bounds.append(-constant)

        clean_row = len(self._action_constants)
        for index, coefficient in self._clean_coefficients.items():
            row_indices.append(clean_row)
            column_indices.append(index)
            values.append(coefficient)
        upper_bounds.append(clean_error_limit - self._clean_constant)
        matrix = coo_matrix(
            (values, (row_indices, column_indices)),
            shape=(clean_row + 1, variable_count),
        ).tocsc()
        objective = np.zeros(variable_count)
        objective[-1] = 1.0
        integrality = np.ones(variable_count, dtype=np.int8)
        integrality[-1] = 0
        result = milp(
            c=objective,
            integrality=integrality,
            bounds=Bounds(np.zeros(variable_count), np.ones(variable_count)),
            constraints=LinearConstraint(
                matrix,
                np.full(clean_row + 1, -np.inf),
                np.asarray(upper_bounds),
            ),
            options={
                "disp": False,
                "time_limit": time_limit,
                "mip_rel_gap": 0.0,
            },
        )
        if not result.success or result.x is None:
            raise RuntimeError(f"deterministic feasibility MILP failed: {result.message}")
        decisions = (result.x[:state_count] >= 0.5).astype(np.int8)
        action_risks = np.asarray(
            [
                constant
                + sum(coefficient * decisions[index] for index, coefficient in coefficients.items())
                for constant, coefficients in zip(
                    self._action_constants, self._action_coefficients
                )
            ]
        )
        clean_error = self._clean_constant + sum(
            coefficient * decisions[index]
            for index, coefficient in self._clean_coefficients.items()
        )
        worst_case = float(action_risks.max())
        if worst_case > float(result.x[-1]) + 1e-7:
            raise RuntimeError("recalculated risk exceeds the MILP game value")
        if clean_error > clean_error_limit + 1e-7:
            raise RuntimeError("recalculated clean risk violates the clean constraint")
        return DeterministicSolution(
            decisions=decisions,
            state_keys=tuple(self._state_keys),
            worst_case_error=worst_case,
            clean_error=float(clean_error),
            action_risks=action_risks,
            solver_gap=float(getattr(result, "mip_gap", 0.0)),
        )

    def solve_lexicographic(
        self,
        clean_error_limit: float,
        majority_decision: Callable[[Hashable], int | None],
        time_limit: float = 14_400.0,
        objective_tolerance: float = 1e-10,
    ) -> DeterministicSolution:
        """Solve the frozen Stage 4 deterministic minimax tie hierarchy.

        A ``None`` majority decision denotes a majority tie. Its expected
        Hamming contribution against the shared fair tie coin is constant, so
        the final canonical lexicographic tier resolves that state.
        """
        if not self._action_constants:
            raise RuntimeError("no attacker actions were added")
        if self._clean_constant is None or self._clean_coefficients is None:
            raise RuntimeError("clean state was not configured")

        started = perf_counter()
        canonical_old_indices = sorted(
            range(len(self._state_keys)),
            key=lambda index: self._state_keys[index],
        )
        old_to_new = {
            old_index: new_index
            for new_index, old_index in enumerate(canonical_old_indices)
        }
        state_keys = tuple(self._state_keys[index] for index in canonical_old_indices)
        action_coefficients = [
            {old_to_new[index]: value for index, value in coefficients.items()}
            for coefficients in self._action_coefficients
        ]
        clean_coefficients = {
            old_to_new[index]: value
            for index, value in self._clean_coefficients.items()
        }
        state_count = len(state_keys)
        variable_count = state_count + 1

        row_indices: list[int] = []
        column_indices: list[int] = []
        values: list[float] = []
        lower_bounds: list[float] = []
        upper_bounds: list[float] = []
        for row, (constant, coefficients) in enumerate(
            zip(self._action_constants, action_coefficients)
        ):
            for index, coefficient in coefficients.items():
                row_indices.append(row)
                column_indices.append(index)
                values.append(coefficient)
            row_indices.append(row)
            column_indices.append(state_count)
            values.append(-1.0)
            lower_bounds.append(-np.inf)
            upper_bounds.append(-constant)
        clean_row = len(self._action_constants)
        for index, coefficient in clean_coefficients.items():
            row_indices.append(clean_row)
            column_indices.append(index)
            values.append(coefficient)
        lower_bounds.append(-np.inf)
        upper_bounds.append(clean_error_limit - self._clean_constant)
        base_matrix = coo_matrix(
            (values, (row_indices, column_indices)),
            shape=(clean_row + 1, variable_count),
        ).tocsc()
        base_lower = np.asarray(lower_bounds, dtype=float)
        base_upper = np.asarray(upper_bounds, dtype=float)
        integrality = np.ones(variable_count, dtype=np.int8)
        integrality[-1] = 0
        variable_bounds = Bounds(
            np.zeros(variable_count),
            np.ones(variable_count),
        )
        extra_rows: list[dict[int, float]] = []
        extra_lower: list[float] = []
        extra_upper: list[float] = []
        observed_gaps: list[float] = []

        def add_constraint(
            coefficients: dict[int, float],
            lower: float,
            upper: float,
        ) -> None:
            extra_rows.append(coefficients)
            extra_lower.append(lower)
            extra_upper.append(upper)

        def run(
            objective: np.ndarray,
            *,
            allow_presolve_fallback: bool = False,
        ):
            remaining = time_limit - (perf_counter() - started)
            if remaining <= 0.0:
                raise TimeoutError("Stage 4 lexicographic solve exceeded its wall-time limit")
            if extra_rows:
                extra_row_indices: list[int] = []
                extra_column_indices: list[int] = []
                extra_values: list[float] = []
                for row, coefficients in enumerate(extra_rows):
                    for index, coefficient in coefficients.items():
                        if abs(coefficient) > 1e-15:
                            extra_row_indices.append(row)
                            extra_column_indices.append(index)
                            extra_values.append(coefficient)
                extra_matrix = coo_matrix(
                    (
                        extra_values,
                        (extra_row_indices, extra_column_indices),
                    ),
                    shape=(len(extra_rows), variable_count),
                ).tocsc()
                matrix = vstack([base_matrix, extra_matrix], format="csc")
                lower = np.concatenate([base_lower, np.asarray(extra_lower)])
                upper = np.concatenate([base_upper, np.asarray(extra_upper)])
            else:
                matrix = base_matrix
                lower = base_lower
                upper = base_upper
            def solve_once(presolve: bool, solve_time_limit: float):
                return milp(
                    c=objective,
                    integrality=integrality,
                    bounds=variable_bounds,
                    constraints=LinearConstraint(matrix, lower, upper),
                    options={
                        "disp": False,
                        "time_limit": max(1.0, solve_time_limit),
                        "mip_rel_gap": 0.0,
                        "presolve": presolve,
                    },
                )

            result = solve_once(True, remaining)
            message = str(result.message)
            if (
                allow_presolve_fallback
                and (not result.success or result.x is None)
                and "infeasible" in message.lower()
            ):
                retry_remaining = time_limit - (perf_counter() - started)
                if retry_remaining <= 0.0:
                    raise TimeoutError(
                        "Stage 4 lexicographic solve exceeded its wall-time limit"
                    )
                # Every refinement has a feasible witness from the previous
                # tier.  HiGHS 1.8.0 can nevertheless presolve the tightened
                # model to infeasible.  Re-solving the identical MILP without
                # presolve is therefore a numerical fallback, not a change to
                # the frozen objective hierarchy.
                result = solve_once(False, retry_remaining)
            if not result.success or result.x is None:
                message = str(result.message)
                if "time" in message.lower():
                    raise TimeoutError(message)
                raise RuntimeError(f"Stage 4 lexicographic MILP failed: {message}")
            observed_gaps.append(float(getattr(result, "mip_gap", 0.0)))
            return result

        def decisions_from(result) -> np.ndarray:
            return (result.x[:state_count] >= 0.5).astype(np.int8)

        def action_risks_for(decisions: np.ndarray) -> np.ndarray:
            return np.asarray(
                [
                    constant
                    + sum(
                        coefficient * decisions[index]
                        for index, coefficient in coefficients.items()
                    )
                    for constant, coefficients in zip(
                        self._action_constants,
                        action_coefficients,
                    )
                ]
            )

        def clean_risk_for(decisions: np.ndarray) -> float:
            return float(
                self._clean_constant
                + sum(
                    coefficient * decisions[index]
                    for index, coefficient in clean_coefficients.items()
                )
            )

        objective = np.zeros(variable_count)
        objective[-1] = 1.0
        primary_result = run(objective)
        primary_decisions = decisions_from(primary_result)
        primary_value = float(action_risks_for(primary_decisions).max())
        primary_upper = primary_value + objective_tolerance
        # Freeze the minimax value directly on every action risk.  This is
        # equivalent to bounding the epigraph variable, but avoids a HiGHS
        # presolve failure observed for a tight continuous epigraph bound in
        # the n=8, a=1, m=1, p=0.80, T=4 ID-state regression cell.
        for constant, coefficients in zip(
            self._action_constants,
            action_coefficients,
        ):
            add_constraint(
                coefficients,
                -np.inf,
                primary_upper - constant,
            )

        objective = np.zeros(variable_count)
        for index, coefficient in clean_coefficients.items():
            objective[index] = coefficient
        clean_result = run(objective, allow_presolve_fallback=True)
        clean_decisions = decisions_from(clean_result)
        clean_value = clean_risk_for(clean_decisions)
        add_constraint(
            clean_coefficients,
            -np.inf,
            clean_value - self._clean_constant + objective_tolerance,
        )

        majority_codes = [majority_decision(key) for key in state_keys]
        hamming_coefficients: dict[int, float] = {}
        hamming_constant = 0.0
        for index, code in enumerate(majority_codes):
            if code is None:
                hamming_constant += 0.5
            elif code == 0:
                hamming_coefficients[index] = 1.0
            elif code == 1:
                hamming_constant += 1.0
                hamming_coefficients[index] = -1.0
            else:
                raise ValueError("majority decision must be 0, 1, or None")
        objective = np.zeros(variable_count)
        for index, coefficient in hamming_coefficients.items():
            objective[index] = coefficient
        hamming_result = run(objective, allow_presolve_fallback=True)
        base_decisions = decisions_from(hamming_result)
        hamming_value = hamming_constant + sum(
            coefficient * base_decisions[index]
            for index, coefficient in hamming_coefficients.items()
        )
        add_constraint(
            hamming_coefficients,
            -np.inf,
            hamming_value - hamming_constant + objective_tolerance,
        )

        ambiguous: set[int] = set()
        all_indices = set(range(state_count))
        final_result = hamming_result
        while True:
            unchecked = sorted(all_indices - ambiguous)
            if not unchecked:
                break
            distance_coefficients: dict[int, float] = {}
            distance_constant = 0.0
            for index in unchecked:
                if base_decisions[index] == 0:
                    distance_coefficients[index] = 1.0
                else:
                    distance_constant += 1.0
                    distance_coefficients[index] = -1.0
            objective = np.zeros(variable_count)
            for index, coefficient in distance_coefficients.items():
                objective[index] = -coefficient
            alternative_result = run(objective, allow_presolve_fallback=True)
            alternative = decisions_from(alternative_result)
            distance = distance_constant + sum(
                coefficient * alternative[index]
                for index, coefficient in distance_coefficients.items()
            )
            if distance <= 1e-7:
                break
            newly_ambiguous = {
                index
                for index in unchecked
                if alternative[index] != base_decisions[index]
            }
            if not newly_ambiguous:
                raise RuntimeError("failed to identify lexicographically ambiguous states")
            ambiguous.update(newly_ambiguous)

        ambiguous_indices = sorted(ambiguous)
        chunk_size = 20
        for start in range(0, len(ambiguous_indices), chunk_size):
            chunk = ambiguous_indices[start : start + chunk_size]
            objective = np.zeros(variable_count)
            for offset, index in enumerate(chunk):
                objective[index] = float(1 << (len(chunk) - offset - 1))
            final_result = run(objective, allow_presolve_fallback=True)
            chunk_decisions = decisions_from(final_result)
            for index in chunk:
                value = float(chunk_decisions[index])
                add_constraint({index: 1.0}, value, value)

        decisions = decisions_from(final_result)
        action_risks = action_risks_for(decisions)
        clean_error = clean_risk_for(decisions)
        worst_case = float(action_risks.max())
        if worst_case > primary_value + 5.0 * objective_tolerance:
            raise RuntimeError("lexicographic tie-breaking changed the primary risk")
        if clean_error > clean_error_limit + 1e-10:
            raise RuntimeError("lexicographic solution violates the clean constraint")
        return DeterministicSolution(
            decisions=decisions,
            state_keys=state_keys,
            worst_case_error=worst_case,
            clean_error=clean_error,
            action_risks=action_risks,
            solver_gap=max(observed_gaps, default=0.0),
        )
