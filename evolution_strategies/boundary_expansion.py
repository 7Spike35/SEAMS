"""Typed parsing for the post-evolution boundary review."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BoundaryExpansionDecision:
    leaf_ids: tuple[str, ...] = ()
    reason: str = ""
    parse_error: str | None = None


def _find_payload(value: Any, depth: int = 0) -> dict[str, Any] | None:
    if depth > 5:
        return None
    if isinstance(value, dict):
        if isinstance(value.get("leaf_ids"), list):
            return value
        for nested in value.values():
            found = _find_payload(nested, depth + 1)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_payload(nested, depth + 1)
            if found is not None:
                return found
    elif isinstance(value, str):
        # Stop-tool results may be serialized by the agent runner before they
        # reach the orchestrator.  In that case a valid payload arrives as a
        # JSON string containing another JSON object, for example
        # ``"{\"leaf_ids\":[],...}"``.  Decode complete JSON values first and
        # recurse so one or more transport encoding layers do not hide the
        # typed payload.  The embedded-fragment scan below remains as a
        # fallback for prose that contains JSON alongside other text.
        try:
            decoded_value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            decoded_value = None
        if decoded_value is not None:
            found = _find_payload(decoded_value, depth + 1)
            if found is not None:
                return found
        decoder = json.JSONDecoder()
        for index, character in enumerate(value):
            if character not in "[{":
                continue
            try:
                decoded, _ = decoder.raw_decode(value, index)
            except json.JSONDecodeError:
                continue
            found = _find_payload(decoded, depth + 1)
            if found is not None:
                return found
    return None


def parse_boundary_expansion(value: str) -> BoundaryExpansionDecision:
    payload = _find_payload(value)
    if payload is None:
        return BoundaryExpansionDecision(
            parse_error="Boundary review did not return a leaf_ids payload"
        )
    leaf_ids = tuple(
        sorted(
            {
                str(leaf_id).strip()
                for leaf_id in payload.get("leaf_ids", [])
                if str(leaf_id).strip()
            }
        )
    )
    return BoundaryExpansionDecision(
        leaf_ids=leaf_ids,
        reason=str(payload.get("reason", "")).strip(),
    )


__all__ = ["BoundaryExpansionDecision", "parse_boundary_expansion"]
