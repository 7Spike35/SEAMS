"""Typed termination tool for the read-only boundary review phase."""

from __future__ import annotations

import json


def submit_boundary_expansion(leaf_ids: list[str], reason: str) -> str:
    """Return a simple, model-friendly expansion decision."""
    normalized = sorted(
        {str(leaf_id).strip() for leaf_id in leaf_ids if str(leaf_id).strip()}
    )
    return json.dumps(
        {"leaf_ids": normalized, "reason": str(reason).strip()},
        ensure_ascii=False,
        separators=(",", ":"),
    )


__all__ = ["submit_boundary_expansion"]
