"""Deterministic enforcement of experimental harness modification boundaries."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .leaves import AtomicLeaf, LeafChange, diff_leaf_indexes, index_workspace


class BoundaryViolation(RuntimeError):
    pass


def snapshot_workspace(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(
            part in {".git", "__pycache__", ".pytest_cache"} for part in relative.parts
        ):
            continue
        snapshot[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def changed_paths(before: dict[str, str], after: dict[str, str]) -> set[str]:
    return {
        path
        for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    }


def assert_only_allowed_changes(
    before: dict[str, str],
    after: dict[str, str],
    allowed_paths: set[str],
) -> set[str]:
    changes = changed_paths(before, after)
    forbidden = changes - allowed_paths
    if forbidden:
        formatted = ", ".join(sorted(forbidden))
        raise BoundaryViolation(
            f"Evolution modified files outside the allowed boundary: {formatted}"
        )
    return changes


def snapshot_atomic_leaves(root: Path) -> dict[str, AtomicLeaf]:
    """Return a semantic Harness snapshot below file granularity."""
    return index_workspace(root)


def assert_only_allowed_leaf_changes(
    before: dict[str, AtomicLeaf],
    after: dict[str, AtomicLeaf],
    allowed_leaf_ids: set[str],
) -> list[LeafChange]:
    """Enforce an allowlist over semantic leaves instead of whole files."""
    changes = diff_leaf_indexes(before, after)
    forbidden = [change.leaf_id for change in changes if change.leaf_id not in allowed_leaf_ids]
    if forbidden:
        formatted = ", ".join(sorted(forbidden))
        raise BoundaryViolation(
            f"Evolution modified atomic leaves outside the allowed boundary: {formatted}"
        )
    return changes
