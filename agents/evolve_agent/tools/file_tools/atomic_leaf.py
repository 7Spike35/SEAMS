"""Boundary-checked atomic leaf edits with inventory-resolved paths."""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import textwrap
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode


_START_LINE = re.compile(
    r"^[ \t]*(?:#|<!--)[ \t]*che-leaf:[ \t]*"
    r"(?P<leaf_id>[A-Za-z0-9_.:/-]+)[ \t]*(?:-->)?[ \t]*(?:\r?\n)?$"
)
_END_LINE = re.compile(
    r"^[ \t]*(?:#|<!--)[ \t]*/che-leaf[ \t]*(?:-->)?[ \t]*(?:\r?\n)?$"
)
_MARKDOWN_HEADING = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")


def validate_leaf_structure(
    path: Path,
    *,
    locator_kind: str,
    original: str,
    updated: str,
    selector: str | None = None,
) -> None:
    """Reject edits that silently change the atomic leaf inventory.

    Unannotated Markdown headings, top-level Python symbols, and top-level YAML
    domains define leaf boundaries. Changing those delimiters while editing one
    existing leaf creates collateral leaves that the controller must later
    reject. Detect that structural drift before writing so the Evolve Agent can
    retry with a true in-place body change.
    """
    if locator_kind == "explicit_marker":
        return
    suffix = path.suffix.casefold()
    if suffix in {".md", ".markdown"}:
        def headings(source: str) -> tuple[tuple[str, str], ...]:
            return tuple(
                (match.group(1), match.group(2).strip())
                for line in source.splitlines()
                if (match := _MARKDOWN_HEADING.match(line))
            )

        if headings(original) != headings(updated):
            raise ValueError(
                "Atomic Markdown edit must preserve the existing heading structure; "
                "put new guidance inside the selected section without adding, "
                "removing, or renaming headings"
            )
    elif suffix == ".py":
        def symbols(source: str) -> tuple[tuple[str, str], ...]:
            tree = ast.parse(source)
            return tuple(
                (
                    "class" if isinstance(node, ast.ClassDef) else "function",
                    node.name,
                )
                for node in tree.body
                if isinstance(
                    node,
                    (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                )
            )

        try:
            original_symbols = symbols(original)
            updated_symbols = symbols(updated)
        except SyntaxError as exc:
            raise ValueError(
                f"Atomic Python edit must leave the file syntactically valid: {exc.msg}"
            ) from exc
        if original_symbols != updated_symbols:
            raise ValueError(
                "Atomic Python edit must preserve existing top-level class and "
                "function boundaries"
            )
    elif suffix in {".yaml", ".yml"} and locator_kind == "yaml_top_level":
        def mapping(source: str) -> dict[str, Any]:
            try:
                value = yaml.safe_load(source)
                node = yaml.compose(source)
            except yaml.YAMLError as exc:
                raise ValueError(
                    f"Atomic YAML edit must leave the file syntactically valid: {exc}"
                ) from exc
            if not isinstance(value, dict) or not isinstance(node, MappingNode):
                raise ValueError("Atomic YAML top-level edit requires a mapping document")
            if len(node.value) != len(value):
                raise ValueError("Atomic YAML edit must not introduce duplicate keys")
            return value

        selected_key = str(selector or "").removeprefix("$.")
        if not selected_key:
            raise ValueError("Atomic YAML top-level edit is missing its selector")
        original_mapping = mapping(original)
        updated_mapping = mapping(updated)
        if selected_key not in original_mapping or selected_key not in updated_mapping:
            raise ValueError(
                f"Atomic YAML edit must preserve selected top-level key {selected_key!r}"
            )
        if set(original_mapping) != set(updated_mapping):
            raise ValueError(
                "Atomic YAML edit must preserve the top-level key inventory"
            )
        collateral = sorted(
            key
            for key in original_mapping
            if key != selected_key
            and original_mapping[key] != updated_mapping[key]
        )
        if collateral:
            raise ValueError(
                "Atomic YAML edit changed sibling top-level keys: "
                + ", ".join(collateral)
            )


def replace_explicit_leaf_body(source: str, leaf_id: str, new_body: str) -> str:
    """Replace exactly one marked leaf body while preserving both delimiters."""
    if "che-leaf:" in str(new_body) or "/che-leaf" in str(new_body):
        raise ValueError("Atomic leaf replacement must not contain boundary markers")
    lines = source.splitlines(keepends=True)
    starts = [
        index
        for index, line in enumerate(lines)
        if (match := _START_LINE.fullmatch(line))
        and match.group("leaf_id") == leaf_id
    ]
    if len(starts) != 1:
        raise ValueError(
            f"Expected exactly one start marker for {leaf_id!r}, found {len(starts)}"
        )
    start = starts[0]
    end = next(
        (index for index in range(start + 1, len(lines)) if _END_LINE.fullmatch(lines[index])),
        None,
    )
    if end is None:
        raise ValueError(f"Missing end marker for {leaf_id!r}")
    if any(_START_LINE.fullmatch(line) for line in lines[start + 1 : end]):
        raise ValueError(f"Nested marker found inside {leaf_id!r}")

    line_ending = "\r\n" if "\r\n" in source else "\n"
    existing_body = lines[start + 1 : end]
    indentation = ""
    for line in existing_body:
        if line.strip():
            indentation = re.match(r"^[ \t]*", line).group(0)
            break
    normalized = textwrap.dedent(str(new_body)).strip("\r\n")
    replacement: list[str] = []
    if normalized:
        for line in normalized.splitlines():
            replacement.append(
                (indentation + line if line.strip() else "") + line_ending
            )
    updated = lines[: start + 1] + replacement + lines[end:]
    return "".join(updated)


def replace_leaf_line_span(
    source: str,
    *,
    start_line: int,
    end_line: int,
    new_body: str,
) -> str:
    """Replace one inventory-owned inclusive line span."""
    lines = source.splitlines(keepends=True)
    if start_line < 1 or end_line < start_line or end_line > len(lines):
        raise ValueError(
            f"Invalid atomic leaf line span {start_line}:{end_line} "
            f"for a {len(lines)}-line file"
        )
    normalized = str(new_body).strip("\r\n")
    if "che-leaf:" in normalized or "/che-leaf" in normalized:
        raise ValueError("Atomic leaf replacement must not contain boundary markers")
    line_ending = "\r\n" if "\r\n" in source else "\n"
    replacement = normalized.replace("\r\n", "\n").replace("\r", "\n")
    replacement = replacement.replace("\n", line_ending)
    if replacement and lines[end_line - 1].endswith(("\n", "\r")):
        replacement += line_ending
    return "".join(lines[: start_line - 1]) + replacement + "".join(lines[end_line:])


def replace_markdown_section_body(
    source: str,
    *,
    start_line: int,
    end_line: int,
    new_body: str,
) -> str:
    """Replace a Markdown section body while preserving its heading identity.

    Markdown section locators include the heading line so the fixed inventory can
    hash and guard the complete section.  ``edit_atomic_leaf``, however, exposes
    a body-replacement contract.  Preserve the existing heading automatically
    instead of requiring the Evolve Agent to copy it into ``new_body``.  Accept
    an identical leading heading for compatibility with older callers, but
    reject a renamed or re-levelled heading explicitly.
    """
    lines = source.splitlines(keepends=True)
    if start_line < 1 or end_line < start_line or end_line > len(lines):
        raise ValueError(
            f"Invalid atomic leaf line span {start_line}:{end_line} "
            f"for a {len(lines)}-line file"
        )
    heading_line = lines[start_line - 1]
    heading = _MARKDOWN_HEADING.match(heading_line.rstrip("\r\n"))
    if heading is None:
        return replace_leaf_line_span(
            source,
            start_line=start_line,
            end_line=end_line,
            new_body=new_body,
        )

    normalized = str(new_body).strip("\r\n")
    body_lines = normalized.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if body_lines and (supplied_heading := _MARKDOWN_HEADING.match(body_lines[0])):
        original_identity = (heading.group(1), heading.group(2).strip())
        supplied_identity = (
            supplied_heading.group(1),
            supplied_heading.group(2).strip(),
        )
        if supplied_identity != original_identity:
            raise ValueError(
                "Atomic Markdown edit must preserve the selected section heading "
                f"{heading_line.rstrip()!r}"
            )
        body_lines = body_lines[1:]

    body = "\n".join(body_lines).strip("\n")
    preserved_section = heading_line.rstrip("\r\n")
    if body:
        preserved_section += "\n" + body
    return replace_leaf_line_span(
        source,
        start_line=start_line,
        end_line=end_line,
        new_body=preserved_section,
    )


def edit_atomic_leaf(
    leaf_id: str,
    new_body: str,
    agent_state: Any = None,
) -> dict[str, Any]:
    """Edit one agent-selected leaf inside the current B_t."""
    try:
        from nexau.archs.sandbox import SandboxStatus
        from nexau.archs.tool.builtin._sandbox_utils import (
            get_sandbox,
            resolve_path,
        )

        leaf_id = str(leaf_id).strip()
        input_dir = Path(os.environ.get("EVOLVE_ITERATION_INPUT", ""))
        workspace_dir = Path(os.environ.get("EVOLVE_WORKSPACE_DIR", ""))
        work_dir = Path(os.environ.get("EVOLVE_WORK_DIR", ""))
        if not leaf_id:
            return {"status": "error", "error": "leaf_id is required"}
        inventory = json.loads(
            (input_dir / "atomic_leaves.json").read_text(encoding="utf-8")
        )
        leaf = next(
            (
                item
                for item in inventory.get("leaves", []) or []
                if item.get("leaf_id") == leaf_id
            ),
            None,
        )
        if leaf is None:
            return {
                "status": "error",
                "error": f"Leaf is missing from atomic inventory: {leaf_id}",
            }
        if str(leaf.get("mutability", "evolvable")) != "evolvable":
            return {
                "status": "error",
                "error": f"Leaf is not evolvable: {leaf_id}",
            }
        boundary_path = input_dir / "modification_boundary.json"
        if boundary_path.exists():
            boundary = json.loads(boundary_path.read_text(encoding="utf-8"))
            editable = set(boundary.get("editable_leaf_ids", []) or [])
        else:
            editable = {
                str(item.get("leaf_id"))
                for item in inventory.get("leaves", []) or []
                if str(item.get("mutability", "evolvable")) == "evolvable"
            }
        if leaf_id not in editable:
            return {
                "status": "error",
                "error": f"Leaf is outside the current editable B_t: {leaf_id}",
            }
        locator = leaf.get("locator", {}) or {}
        if locator.get("kind") == "virtual_create":
            return {
                "status": "error",
                "error": (
                    f"{leaf_id} is a virtual creation atom; use write_file or "
                    "apply_patch to create its concrete asset"
                ),
            }
        relative = Path(str(locator.get("path", "")))
        if not relative.parts or relative.is_absolute() or ".." in relative.parts:
            return {"status": "error", "error": "Selected leaf has an invalid path"}
        workspace_relative = workspace_dir.resolve().relative_to(work_dir.resolve())
        file_path = str(workspace_relative / relative)

        sandbox = get_sandbox(agent_state)
        resolved = resolve_path(file_path, sandbox)
        if not sandbox.file_exists(resolved):
            return {"status": "error", "error": f"File not found: {file_path}"}
        info = sandbox.get_file_info(resolved)
        if info.is_directory:
            return {"status": "error", "error": f"Path is a directory: {file_path}"}
        read_result = sandbox.read_file(resolved, encoding="utf-8", binary=False)
        if read_result.status != SandboxStatus.SUCCESS:
            return {
                "status": "error",
                "error": read_result.error or f"Failed to read {file_path}",
            }
        original = read_result.content if isinstance(read_result.content, str) else ""
        if locator.get("kind") == "explicit_marker":
            updated = replace_explicit_leaf_body(original, leaf_id, new_body)
        elif locator.get("kind") == "markdown_section":
            updated = replace_markdown_section_body(
                original,
                start_line=int(locator.get("start_line") or 0),
                end_line=int(locator.get("end_line") or 0),
                new_body=new_body,
            )
        else:
            updated = replace_leaf_line_span(
                original,
                start_line=int(locator.get("start_line") or 0),
                end_line=int(locator.get("end_line") or 0),
                new_body=new_body,
            )
        validate_leaf_structure(
            relative,
            locator_kind=str(locator.get("kind", "")),
            original=original,
            updated=updated,
            selector=str(locator.get("selector", "")),
        )
        if updated == original:
            return {
                "status": "error",
                "error": "The requested leaf body is unchanged",
                "leaf_id": leaf_id,
            }
        write_result = sandbox.write_file(
            resolved,
            updated,
            encoding="utf-8",
            binary=False,
            create_directories=False,
        )
        if write_result.status != SandboxStatus.SUCCESS:
            return {
                "status": "error",
                "error": write_result.error or f"Failed to write {file_path}",
            }
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=str(Path(file_path)),
                tofile=str(Path(file_path)),
            )
        )
        return {
            "status": "success",
            "file_path": file_path,
            "leaf_id": leaf_id,
            "diff": diff,
            "markers_preserved": True,
        }
    except (json.JSONDecodeError, ValueError, OSError, UnicodeError) as exc:
        return {
            "status": "error",
            "error": str(exc),
            "leaf_id": str(leaf_id),
        }


__all__ = [
    "edit_atomic_leaf",
    "replace_explicit_leaf_body",
    "replace_leaf_line_span",
    "replace_markdown_section_body",
    "validate_leaf_structure",
]
