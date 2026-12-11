"""Authenticated-source token normalization and record encoders.

The simulators already store at most one token column per source. This module
also provides a small trace adapter for external event logs: the earliest
authenticated token from a source is retained and later duplicates are ignored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SourceToken:
    source_id: int
    label: int
    first_arrival_round: int


def deduplicate_source_tokens(
    tokens: Iterable[SourceToken], expected_sources: Iterable[int], horizon: int
) -> dict[int, SourceToken]:
    """Return one earliest token per expected authenticated source ID.

    Repeated copies with the same source label are suppressed. Conflicting
    labels for one authenticated source are rejected because they cannot be
    represented by the one-token-per-source sensing model.
    """
    allowed = set(int(source) for source in expected_sources)
    result: dict[int, SourceToken] = {}
    for token in tokens:
        source = int(token.source_id)
        label = int(token.label)
        round_index = int(token.first_arrival_round)
        if source not in allowed:
            raise ValueError(f"unexpected source ID {source}")
        if label not in (0, 1):
            raise ValueError("token labels must be binary")
        if not 1 <= round_index <= horizon:
            raise ValueError("non-sink token arrival must lie within the horizon")
        previous = result.get(source)
        if previous is None:
            result[source] = SourceToken(source, label, round_index)
        elif previous.label != label:
            raise ValueError(f"conflicting labels for authenticated source {source}")
        elif round_index < previous.first_arrival_round:
            result[source] = SourceToken(source, label, round_index)
    return result


def encode_record(
    representation: str,
    local_label: int,
    tokens: Iterable[SourceToken],
    expected_sources: Iterable[int],
    horizon: int,
) -> tuple[int, ...]:
    """Encode Count, ID, Time, or Full data after per-source deduplication.

    Time uses absolute first-arrival rounds, matching the released two-hop
    experiment data. Source IDs are ordered increasingly in ID and Full keys.
    """
    if int(local_label) not in (0, 1):
        raise ValueError("local_label must be binary")
    sources = tuple(sorted(set(int(source) for source in expected_sources)))
    received = deduplicate_source_tokens(tokens, sources, horizon)
    local = int(local_label)
    same = {source for source, token in received.items() if token.label == local}
    opposite = set(received) - same
    missing = set(sources) - set(received)

    if representation == "count":
        return (local, len(same), len(opposite), len(missing), int(horizon))
    if representation == "id":
        status = tuple(0 if source in missing else 1 if source in same else 2 for source in sources)
        return (local, *status, int(horizon))
    if representation == "time":
        histogram = []
        for round_index in range(1, horizon + 1):
            histogram.extend((
                sum(received[s].first_arrival_round == round_index for s in same),
                sum(received[s].first_arrival_round == round_index for s in opposite),
            ))
        return (local, len(missing), *histogram, int(horizon))
    if representation == "full":
        values = [local]
        for source in sources:
            token = received.get(source)
            values.extend((0, -1) if token is None else (
                1 if token.label == local else 2, token.first_arrival_round
            ))
        values.append(int(horizon))
        return tuple(values)
    raise ValueError(f"unknown record representation {representation!r}")
