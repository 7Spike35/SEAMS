"""Atomic Harness asset discovery and leaf-level diffs.

Harness component kinds are ownership namespaces. Runtime-managed per-episode
memory entries are not workspace files and therefore never enter the editable
leaf universe. ``ShortTermMEMORY.md`` owns evolvable write/recall policy, while
the concrete memory instance remains process-local in the Actor runtime.

Explicit markers are preferred for hot spots::

    # che-leaf: tool.run_shell.background_policy
    ...
    # /che-leaf

    <!-- che-leaf: system_rule.verify_before_finish -->
    ...
    <!-- /che-leaf -->

Unannotated files are still useful: Python symbols, Markdown heading sections,
and top-level YAML configuration domains are indexed deterministically as a
migration path.

``playbook.md`` is deliberately absent from this inventory. It is an ACE
reproduction asset, not part of CHE's dynamic modification boundary.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import yaml
from yaml.nodes import MappingNode, Node


class ComponentKind(StrEnum):
    SYSTEM_RULES = "system_rules"
    TOOL_DESCRIPTIONS = "tool_descriptions"
    TOOL_IMPLEMENTATIONS = "tool_implementations"
    MIDDLEWARE = "middleware"
    SKILLS = "skills"
    SUB_AGENTS = "sub_agents"
    LONG_TERM_MEMORY = "long_term_memory"
    SHORT_TERM_MEMORY = "short_term_memory"


class LeafMutability(StrEnum):
    """How an indexed atom participates in Harness evolution."""

    EVOLVABLE = "evolvable"
    # Guard-only source structure. It is hashed so collateral edits are caught,
    # but it never enters seed, expansion, or contraction.
    STRUCTURAL = "structural"
    EPISODIC_STATE = "episodic_state"


class LeafChangeKind(StrEnum):
    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"


@dataclass(frozen=True)
class SourceLocator:
    path: str
    kind: str
    selector: str
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True)
class AtomicLeaf:
    leaf_id: str
    component: ComponentKind
    leaf_type: str
    locator: SourceLocator
    content_hash: str
    mutability: LeafMutability = LeafMutability.EVOLVABLE
    content_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["component"] = self.component.value
        data["mutability"] = self.mutability.value
        return data


@dataclass(frozen=True)
class LeafChange:
    leaf_id: str
    kind: LeafChangeKind
    component: ComponentKind
    path: str
    before_hash: str | None
    after_hash: str | None
    mutability: LeafMutability = LeafMutability.EVOLVABLE

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kind"] = self.kind.value
        data["component"] = self.component.value
        data["mutability"] = self.mutability.value
        return data


@dataclass(frozen=True)
class ProbeUnit:
    """A causally meaningful write-permission unit over raw atomic leaves."""

    unit_id: str
    primary_leaf_id: str
    member_leaf_ids: tuple[str, ...]


_IGNORED_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
_MARKER_START = re.compile(
    r"(?:#|<!--)\s*che-leaf:\s*([A-Za-z0-9_.:/-]+)\s*(?:-->)?"
)
_MARKER_END = re.compile(r"(?:#|<!--)\s*/che-leaf\s*(?:-->)?")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SHORT_TERM_MEMORY_FILES = {
    "shorttermmemory.md",
    "short_term_memory.md",
}
_BOUNDARY_EXCLUDED_FILES = {"playbook.md"}
_CREATION_LEAF_PREFIX = "create:"
_EVOLVABLE_SYSTEM_YAML_DOMAINS = {
    "middlewares",
    "skills",
    "stop_tools",
    "sub_agents",
    "tools",
}
_EVOLVABLE_TOOL_DESCRIPTION_YAML_DOMAINS = {
    "description",
    "input_schema",
}
_COMPONENT_DIRECTORY_PARTS = {
    ComponentKind.SKILLS: {"skills"},
    ComponentKind.SUB_AGENTS: {"sub_agents", "sub-agents"},
    # NexAU harnesses in the wild use both spellings.  The virtual
    # ``create:middleware`` atom owns the component, not one spelling of its
    # package directory, so both must resolve to the same ownership namespace.
    ComponentKind.MIDDLEWARE: {"middleware", "middlewares"},
    ComponentKind.TOOL_DESCRIPTIONS: {"tool_descriptions"},
    ComponentKind.TOOL_IMPLEMENTATIONS: {"tools"},
}
_CREATION_REGISTRATION_SELECTORS = {
    ComponentKind.MIDDLEWARE: "$.middlewares",
    ComponentKind.SKILLS: "$.skills",
    ComponentKind.SUB_AGENTS: "$.sub_agents",
}


def _hash_content(value: Any) -> str:
    if not isinstance(value, str):
        value = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _preview(value: str, limit: int = 160) -> str:
    normalized = re.sub(r"\s+", " ", value).strip()
    return normalized[:limit]


def classify_component(relative_path: str | PurePosixPath) -> ComponentKind | None:
    path = PurePosixPath(relative_path)
    parts = tuple(part.lower() for part in path.parts)
    part_set = set(parts)
    name = path.name.lower()

    if name in _BOUNDARY_EXCLUDED_FILES:
        return None

    # The more specific package ownership checks must precede generic names
    # such as "tools" because a skill may contain its own scripts/tools.
    if part_set & _COMPONENT_DIRECTORY_PARTS[ComponentKind.SKILLS]:
        return ComponentKind.SKILLS
    if part_set & _COMPONENT_DIRECTORY_PARTS[ComponentKind.SUB_AGENTS]:
        return ComponentKind.SUB_AGENTS
    if part_set & _COMPONENT_DIRECTORY_PARTS[ComponentKind.MIDDLEWARE]:
        return ComponentKind.MIDDLEWARE
    if (
        part_set
        & _COMPONENT_DIRECTORY_PARTS[ComponentKind.TOOL_DESCRIPTIONS]
        or name.endswith(".tool.yaml")
    ):
        return ComponentKind.TOOL_DESCRIPTIONS
    if part_set & _COMPONENT_DIRECTORY_PARTS[ComponentKind.TOOL_IMPLEMENTATIONS]:
        return ComponentKind.TOOL_IMPLEMENTATIONS
    if name in _SHORT_TERM_MEMORY_FILES:
        return ComponentKind.SHORT_TERM_MEMORY
    if name in {
        "longtermmemory.md",
        "long_term_memory.md",
        "memory.md",
    }:
        return ComponentKind.LONG_TERM_MEMORY
    if name in {
        "systemprompt.md",
        "system_prompt.md",
        "agents.md",
        "soul.md",
        "code_agent.yaml",
        "agent.yaml",
    }:
        return ComponentKind.SYSTEM_RULES
    return None


def _leaf_id(component: ComponentKind, path: str, selector: str) -> str:
    safe_selector = re.sub(r"\s+", "_", selector.strip())
    return f"{component.value}:{path}#{safe_selector}"


def creation_leaf_id(component: ComponentKind) -> str:
    """Return the stable virtual atom that owns post-schema assets."""
    return f"{_CREATION_LEAF_PREFIX}{component.value}"


def is_creation_leaf_id(leaf_id: str) -> bool:
    return str(leaf_id).startswith(_CREATION_LEAF_PREFIX)


def creation_component(leaf_id: str) -> ComponentKind | None:
    if not is_creation_leaf_id(leaf_id):
        return None
    try:
        return ComponentKind(str(leaf_id)[len(_CREATION_LEAF_PREFIX) :])
    except ValueError:
        return None


def creation_leaves() -> dict[str, AtomicLeaf]:
    """Create the fixed virtual creation capability for every component kind.

    These are ordinary evolvable boundary atoms. They have no source span;
    when admitted into B_t they authorize additions in their component and own
    those additions for the rest of the experiment.
    """
    result: dict[str, AtomicLeaf] = {}
    for component in ComponentKind:
        leaf_id = creation_leaf_id(component)
        result[leaf_id] = AtomicLeaf(
            leaf_id=leaf_id,
            component=component,
            leaf_type="creation_scope",
            locator=SourceLocator(
                path="",
                kind="virtual_create",
                selector=component.value,
            ),
            content_hash=_hash_content([]),
            mutability=LeafMutability.EVOLVABLE,
            content_preview=f"Create new {component.value} assets",
        )
    return result


def _tool_creation_member_ids(
    leaves: dict[str, AtomicLeaf],
) -> tuple[str, ...]:
    create_description = creation_leaf_id(ComponentKind.TOOL_DESCRIPTIONS)
    create_implementation = creation_leaf_id(ComponentKind.TOOL_IMPLEMENTATIONS)
    registrations = sorted(
        leaf_id
        for leaf_id, leaf in leaves.items()
        if leaf.mutability == LeafMutability.EVOLVABLE
        and leaf.component == ComponentKind.SYSTEM_RULES
        and leaf.locator.selector == "$.tools"
    )
    required = [create_description, create_implementation, *registrations]
    if (
        create_description not in leaves
        or create_implementation not in leaves
        or not registrations
    ):
        return ()
    return tuple(sorted(required))


def _registered_creation_member_ids(
    leaves: dict[str, AtomicLeaf],
    component: ComponentKind,
) -> tuple[str, ...]:
    """Return the creation atom plus its required agent registration atom.

    Middleware, skill, and sub-agent assets are not runnable merely because a
    file exists.  Their ``code_agent.yaml`` registration is part of the same
    creation operation, so boundary permission and selected-B0 probes must
    treat both writes as one causally indivisible unit.
    """

    selector = _CREATION_REGISTRATION_SELECTORS.get(component)
    create_id = creation_leaf_id(component)
    if selector is None or create_id not in leaves:
        return ()
    registrations = sorted(
        leaf_id
        for leaf_id, leaf in leaves.items()
        if leaf.mutability == LeafMutability.EVOLVABLE
        and leaf.component == ComponentKind.SYSTEM_RULES
        and leaf.locator.selector == selector
    )
    if not registrations:
        return ()
    return tuple(sorted([create_id, *registrations]))


def _creation_dependency_member_ids(
    leaf_id: str,
    leaves: dict[str, AtomicLeaf],
) -> tuple[str, ...]:
    if leaf_id in {
        creation_leaf_id(ComponentKind.TOOL_DESCRIPTIONS),
        creation_leaf_id(ComponentKind.TOOL_IMPLEMENTATIONS),
    }:
        return _tool_creation_member_ids(leaves)
    component = creation_component(leaf_id)
    if component is None:
        return ()
    return _registered_creation_member_ids(leaves, component)


def build_probe_units(
    leaves: dict[str, AtomicLeaf],
    *,
    seed: str,
) -> tuple[ProbeUnit, ...]:
    """Build deterministic, non-overlapping probe units for a fixed schema."""
    evolvable = {
        leaf_id
        for leaf_id, leaf in leaves.items()
        if leaf.mutability == LeafMutability.EVOLVABLE
    }
    units: list[ProbeUnit] = []
    grouped: set[str] = set()
    tool_members = tuple(
        leaf_id
        for leaf_id in _tool_creation_member_ids(leaves)
        if leaf_id in evolvable
    )
    if tool_members:
        units.append(
            ProbeUnit(
                unit_id="probe_unit:tool_creation",
                primary_leaf_id=creation_leaf_id(
                    ComponentKind.TOOL_IMPLEMENTATIONS
                ),
                member_leaf_ids=tool_members,
            )
        )
        grouped.update(tool_members)
    for component in (
        ComponentKind.MIDDLEWARE,
        ComponentKind.SKILLS,
        ComponentKind.SUB_AGENTS,
    ):
        members = tuple(
            leaf_id
            for leaf_id in _registered_creation_member_ids(leaves, component)
            if leaf_id in evolvable
        )
        if not members:
            continue
        units.append(
            ProbeUnit(
                unit_id=f"probe_unit:{component.value}_creation",
                primary_leaf_id=creation_leaf_id(component),
                member_leaf_ids=members,
            )
        )
        grouped.update(members)
    units.extend(
        ProbeUnit(
            unit_id=f"probe_unit:leaf:{leaf_id}",
            primary_leaf_id=leaf_id,
            member_leaf_ids=(leaf_id,),
        )
        for leaf_id in sorted(evolvable - grouped)
    )
    return tuple(
        sorted(
            units,
            key=lambda unit: (
                hashlib.sha256(
                    f"{seed}:{unit.unit_id}".encode("utf-8")
                ).hexdigest(),
                unit.unit_id,
            ),
        )
    )


def dependency_closed_leaf_ids(
    leaf_ids: Iterable[str],
    leaves: dict[str, AtomicLeaf],
) -> set[str]:
    """Expand creation permissions to their runnable dependency closures."""
    requested = {str(leaf_id) for leaf_id in leaf_ids}
    for leaf_id in tuple(requested):
        requested.update(_creation_dependency_member_ids(leaf_id, leaves))
    return requested


def _leaf_mutability(path: str) -> LeafMutability:
    # Concrete episode memory lives in the evaluator's process-local runtime,
    # not in a Harness file. ShortTermMEMORY.md is a policy asset.
    return LeafMutability.EVOLVABLE


def _explicit_blocks(lines: list[str]) -> list[tuple[str, int, int, str]]:
    blocks: list[tuple[str, int, int, str]] = []
    active: tuple[str, int] | None = None
    for index, line in enumerate(lines, start=1):
        start = _MARKER_START.search(line)
        if start:
            if active is not None:
                raise ValueError(
                    f"Nested che-leaf marker at line {index}; active leaf is {active[0]!r}"
                )
            active = (start.group(1), index)
            continue
        if _MARKER_END.search(line):
            if active is None:
                raise ValueError(f"Unmatched /che-leaf marker at line {index}")
            marker_id, start_line = active
            content = "".join(lines[start_line:index - 1])
            blocks.append((marker_id, start_line, index, content))
            active = None
    if active is not None:
        raise ValueError(f"Unclosed che-leaf marker {active[0]!r} at line {active[1]}")
    return blocks


def _ranges_overlap(
    start: int, end: int, ranges: Iterable[tuple[int, int]]
) -> bool:
    return any(
        start <= range_end and range_start <= end
        for range_start, range_end in ranges
    )


def _source_without_ranges(
    lines: list[str],
    start: int,
    end: int,
    excluded_ranges: Iterable[tuple[int, int]],
) -> str:
    ranges = tuple(excluded_ranges)
    return "".join(
        line
        for line_number, line in enumerate(lines[start - 1 : end], start=start)
        if not _ranges_overlap(line_number, line_number, ranges)
    )


def _remaining_line_ranges(
    start: int,
    end: int,
    excluded_ranges: Iterable[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return contiguous, non-overlapping ranges not owned by another leaf."""
    if end < start:
        return []
    excluded = sorted(
        (
            max(start, range_start),
            min(end, range_end),
        )
        for range_start, range_end in excluded_ranges
        if range_end >= start and range_start <= end
    )
    remaining: list[tuple[int, int]] = []
    cursor = start
    for range_start, range_end in excluded:
        if range_end < cursor:
            continue
        if cursor < range_start:
            remaining.append((cursor, range_start - 1))
        cursor = max(cursor, range_end + 1)
    if cursor <= end:
        remaining.append((cursor, end))
    return remaining


def _make_leaf(
    *,
    component: ComponentKind,
    path: str,
    leaf_type: str,
    locator_kind: str,
    selector: str,
    content: Any,
    start_line: int | None = None,
    end_line: int | None = None,
    explicit_id: str | None = None,
    mutability: LeafMutability | None = None,
) -> AtomicLeaf:
    text = content if isinstance(content, str) else json.dumps(
        content, ensure_ascii=False, sort_keys=True
    )
    return AtomicLeaf(
        leaf_id=explicit_id or _leaf_id(component, path, selector),
        component=component,
        leaf_type=leaf_type,
        locator=SourceLocator(
            path=path,
            kind=locator_kind,
            selector=selector,
            start_line=start_line,
            end_line=end_line,
        ),
        content_hash=_hash_content(content),
        mutability=mutability or _leaf_mutability(path),
        content_preview=_preview(text),
    )


def _index_python(path: str, source: str, component: ComponentKind) -> list[AtomicLeaf]:
    lines = source.splitlines(keepends=True)
    explicit = _explicit_blocks(lines)
    leaves: list[AtomicLeaf] = [
        _make_leaf(
            component=component,
            path=path,
            leaf_type="explicit_block",
            locator_kind="explicit_marker",
            selector=marker_id,
            content=content,
            start_line=start,
            end_line=end,
            explicit_id=marker_id,
        )
        for marker_id, start, end, content in explicit
    ]
    marker_ranges = [(start, end) for _, start, end, _ in explicit]

    def source_for(
        start: int, end: int, extra_ranges: Iterable[tuple[int, int]] = ()
    ) -> str:
        return _source_without_ranges(
            lines, start, end, (*marker_ranges, *tuple(extra_ranges))
        )

    try:
        tree = ast.parse(source)
    except SyntaxError:
        remainder = source_for(1, len(lines))
        if leaves and remainder.strip():
            leaves.append(
                _make_leaf(
                    component=component,
                    path=path,
                    leaf_type="python_unparsed_remainder",
                    locator_kind="file_remainder",
                    selector="unmarked",
                    content=remainder,
                    start_line=1,
                    end_line=len(lines),
                    mutability=LeafMutability.STRUCTURAL,
                )
            )
        return leaves or [
            _make_leaf(
                component=component,
                path=path,
                leaf_type="python_file_unparsed",
                locator_kind="file",
                selector="file",
                content=source,
                start_line=1,
                end_line=len(lines),
                mutability=LeafMutability.STRUCTURAL,
            )
        ]

    top_level_ranges: list[tuple[int, int]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            end = node.end_lineno or node.lineno
            top_level_ranges.append((start, end))
            has_marker = _ranges_overlap(start, end, marker_ranges)
            selector = node.name + (".remainder" if has_marker else "")
            content = source_for(start, end)
            if content.strip():
                leaves.append(
                    _make_leaf(
                        component=component,
                        path=path,
                        leaf_type="python_function",
                        locator_kind="python_symbol",
                        selector=selector,
                        content=content,
                        start_line=start,
                        end_line=end,
                        # A symbol remainder containing an explicit child leaf is
                        # non-contiguous. Keep it as a collateral-change guard,
                        # but never offer its whole-symbol locator for editing.
                        mutability=(
                            LeafMutability.STRUCTURAL if has_marker else None
                        ),
                    )
                )
        elif isinstance(node, ast.ClassDef):
            class_start = (
                node.decorator_list[0].lineno if node.decorator_list else node.lineno
            )
            class_end = node.end_lineno or node.lineno
            top_level_ranges.append((class_start, class_end))
            # A class usually represents one stateful behavior contract. Method
            # level indexing made large middleware and tools dominate the leaf
            # universe even though their methods must normally change together.
            # Explicit markers can still isolate genuinely independent hot spots.
            content = source_for(class_start, class_end)
            if content.strip():
                has_marker = _ranges_overlap(
                    class_start, class_end, marker_ranges
                )
                leaves.append(
                    _make_leaf(
                        component=component,
                        path=path,
                        leaf_type="python_class",
                        locator_kind="python_symbol",
                        selector=(
                            node.name + ".remainder"
                            if has_marker
                            else node.name
                        ),
                        content=content,
                        start_line=class_start,
                        end_line=class_end,
                        mutability=(
                            LeafMutability.STRUCTURAL if has_marker else None
                        ),
                    )
                )

    # Module-level imports, assignments, and statements may occur in multiple
    # places around top-level symbols. Index each meaningful contiguous segment
    # separately so its writable locator owns exactly the content that was
    # hashed. The first selector retains the historical module_contract ID.
    module_segments: list[tuple[int, int, str]] = []
    for start, end in _remaining_line_ranges(
        1,
        len(lines),
        (*marker_ranges, *top_level_ranges),
    ):
        while start <= end and not lines[start - 1].strip():
            start += 1
        while start <= end and not lines[end - 1].strip():
            end -= 1
        if start <= end:
            module_segments.append(
                (start, end, "".join(lines[start - 1 : end]))
            )
    for segment_index, (start, end, content) in enumerate(
        module_segments, start=1
    ):
        selector = (
            "module_contract"
            if segment_index == 1
            else f"module_contract.{segment_index}"
        )
        leaves.append(
            _make_leaf(
                component=component,
                path=path,
                leaf_type="python_module_contract",
                locator_kind="python_module_segment",
                selector=selector,
                content=content,
                start_line=start,
                end_line=end,
            )
        )

    return leaves or [
        _make_leaf(
            component=component,
            path=path,
            leaf_type="python_module",
            locator_kind="file",
            selector="module",
            content=source,
            start_line=1,
            end_line=len(lines),
        )
    ]


def _slug(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    slug = re.sub(r"[^\w]+", "-", normalized, flags=re.UNICODE).strip("-_")
    slug = slug.replace("_", "-")
    return slug or "section"


def _index_markdown(
    path: str, source: str, component: ComponentKind
) -> list[AtomicLeaf]:
    lines = source.splitlines(keepends=True)
    explicit = _explicit_blocks(lines)
    leaves: list[AtomicLeaf] = [
        _make_leaf(
            component=component,
            path=path,
            leaf_type="explicit_block",
            locator_kind="explicit_marker",
            selector=marker_id,
            content=content,
            start_line=start,
            end_line=end,
            explicit_id=marker_id,
        )
        for marker_id, start, end, content in explicit
    ]
    marker_ranges = [(start, end) for _, start, end, _ in explicit]

    # Explicit markers are the behavior-level contract. Everything else is a
    # single structural remainder so headings, ownership prose, and delimiters
    # stay protected without appearing as dozens of candidate leaves.
    if explicit:
        remainder = _source_without_ranges(lines, 1, len(lines), marker_ranges)
        if remainder.strip():
            leaves.append(
                _make_leaf(
                    component=component,
                    path=path,
                    leaf_type="markdown_remainder",
                    locator_kind="file_remainder",
                    selector="unmarked",
                    content=remainder,
                    start_line=1,
                    end_line=len(lines),
                    mutability=LeafMutability.STRUCTURAL,
                )
            )
        return leaves

    # Unannotated Markdown is a migration path, not a reason to expose every
    # paragraph and bullet independently. Split only at headings; a heading and
    # all content until the next heading form one reviewable behavior section.
    heading_lines: list[int] = []
    fence: tuple[str, int] | None = None
    for index, line in enumerate(lines, start=1):
        stripped = line.rstrip("\n")
        if fence is not None:
            character, minimum_length = fence
            if re.match(
                rf"^\s*{re.escape(character)}{{{minimum_length},}}\s*$", stripped
            ):
                fence = None
            continue
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence_match:
            marker = fence_match.group(1)
            fence = (marker[0], len(marker))
            continue
        if _HEADING.match(stripped):
            heading_lines.append(index)
    starts = ([1] if not heading_lines or heading_lines[0] > 1 else []) + heading_lines
    selector_counts: dict[str, int] = {}
    for offset, start in enumerate(starts):
        end = (starts[offset + 1] - 1) if offset + 1 < len(starts) else len(lines)
        content = "".join(lines[start - 1 : end])
        if not content.strip():
            continue
        heading_match = _HEADING.match(lines[start - 1].rstrip("\n"))
        base_selector = _slug(heading_match.group(2)) if heading_match else "root"
        selector_counts[base_selector] = selector_counts.get(base_selector, 0) + 1
        count = selector_counts[base_selector]
        selector = base_selector if count == 1 else f"{base_selector}-{count:02d}"
        leaves.append(
            _make_leaf(
                component=component,
                path=path,
                leaf_type="markdown_section",
                locator_kind="markdown_section",
                selector=selector,
                content=content,
                start_line=start,
                end_line=end,
            )
        )
    return leaves


def _yaml_node_line_range(node: Node, start_line: int | None = None) -> tuple[int, int]:
    start = start_line or node.start_mark.line + 1
    # PyYAML points to column 0 of the following line for block collection
    # endings, and to the current line for scalar endings.
    end = node.end_mark.line + (1 if node.end_mark.column else 0)
    return start, max(start, end)



def _index_yaml(path: str, source: str, component: ComponentKind) -> list[AtomicLeaf]:
    lines = source.splitlines(keepends=True)
    explicit = _explicit_blocks(lines)
    leaves = [
        _make_leaf(
            component=component,
            path=path,
            leaf_type="explicit_block",
            locator_kind="explicit_marker",
            selector=marker_id,
            content=content,
            start_line=start,
            end_line=end,
            explicit_id=marker_id,
        )
        for marker_id, start, end, content in explicit
    ]
    marker_ranges = [(start, end) for _, start, end, _ in explicit]
    try:
        value = yaml.safe_load(source)
        node = yaml.compose(source)
    except yaml.YAMLError:
        value = None
        node = None
    if value is None or node is None:
        remainder = _source_without_ranges(lines, 1, len(lines), marker_ranges)
        if leaves and remainder.strip():
            leaves.append(
                _make_leaf(
                    component=component,
                    path=path,
                    leaf_type="yaml_unparsed_remainder",
                    locator_kind="file_remainder",
                    selector="unmarked",
                    content=remainder,
                    start_line=1,
                    end_line=len(lines),
                    mutability=LeafMutability.STRUCTURAL,
                )
            )
        return leaves or [
            _make_leaf(
                component=component,
                path=path,
                leaf_type="yaml_file_unparsed",
                locator_kind="file",
                selector="file",
                content=source,
                mutability=LeafMutability.STRUCTURAL,
            )
        ]
    if (
        isinstance(value, dict)
        and isinstance(node, MappingNode)
        and len(node.value) != len(value)
    ):
        raise ValueError(f"Duplicate YAML mapping keys are not allowed in {path}")

    # Marker-authored YAML already declares its independent behavior leaves.
    # Collapse all schema and registration structure around them into one
    # protected remainder instead of recursively exposing type/enum/required.
    if explicit:
        remainder = _source_without_ranges(lines, 1, len(lines), marker_ranges)
        if remainder.strip():
            leaves.append(
                _make_leaf(
                    component=component,
                    path=path,
                    leaf_type="yaml_remainder",
                    locator_kind="file_remainder",
                    selector="unmarked",
                    content=remainder,
                    start_line=1,
                    end_line=len(lines),
                    mutability=LeafMutability.STRUCTURAL,
                )
            )
        return leaves

    # For unannotated YAML, each top-level configuration domain is one behavior
    # atom. Registration domains in the Actor configuration are writable so a
    # created implementation can be wired into the Harness.  A tool's natural-
    # language contract and input schema are also behavior: keeping them
    # structural forced an evolve agent to duplicate an existing description
    # file and repoint the registration merely to improve its guidance.  Tool
    # identity fields (name/type), provider/model, sandbox, tracing, and other
    # runtime settings remain structural guards.
    if isinstance(value, dict) and isinstance(node, MappingNode):
        for (key, _), (key_node, child_node) in zip(value.items(), node.value):
            selector = f"$.{key}"
            start = key_node.start_mark.line + 1
            _, end = _yaml_node_line_range(child_node, start)
            content = "".join(lines[start - 1 : end])
            leaves.append(
                _make_leaf(
                    component=component,
                    path=path,
                    leaf_type="yaml_top_level",
                    locator_kind="yaml_top_level",
                    selector=selector,
                    content=content,
                    start_line=start,
                    end_line=end,
                    mutability=(
                        LeafMutability.EVOLVABLE
                        if (
                            component == ComponentKind.SYSTEM_RULES
                            and str(key) in _EVOLVABLE_SYSTEM_YAML_DOMAINS
                        )
                        or (
                            component == ComponentKind.TOOL_DESCRIPTIONS
                            and str(key)
                            in _EVOLVABLE_TOOL_DESCRIPTION_YAML_DOMAINS
                        )
                        else LeafMutability.STRUCTURAL
                    ),
                )
            )
        return leaves

    leaves.append(
        _make_leaf(
            component=component,
            path=path,
            leaf_type="yaml_document",
            locator_kind="file",
            selector="$",
            content=source,
            start_line=1,
            end_line=len(lines),
            mutability=LeafMutability.STRUCTURAL,
        )
    )
    return leaves


def index_file(root: Path, file_path: Path) -> list[AtomicLeaf]:
    relative = file_path.relative_to(root).as_posix()
    component = classify_component(relative)
    if component is None:
        return []
    try:
        source = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    suffix = file_path.suffix.lower()
    if suffix == ".py":
        return _index_python(relative, source, component)
    if suffix in {".yaml", ".yml"}:
        return _index_yaml(relative, source, component)
    if suffix in {".md", ".txt"}:
        return _index_markdown(relative, source, component)
    return [
        _make_leaf(
            component=component,
            path=relative,
            leaf_type="file",
            locator_kind="file",
            selector="file",
            content=source,
        )
    ]


def _assert_disjoint_evolvable_ranges(leaves: Iterable[AtomicLeaf]) -> None:
    """Reject inventories whose independently editable source ranges overlap."""
    by_path: dict[str, list[AtomicLeaf]] = {}
    for leaf in leaves:
        locator = leaf.locator
        if (
            leaf.mutability != LeafMutability.EVOLVABLE
            or locator.start_line is None
            or locator.end_line is None
        ):
            continue
        by_path.setdefault(locator.path, []).append(leaf)
    for path, path_leaves in by_path.items():
        ordered = sorted(
            path_leaves,
            key=lambda leaf: (
                int(leaf.locator.start_line or 0),
                int(leaf.locator.end_line or 0),
                leaf.leaf_id,
            ),
        )
        for previous, current in zip(ordered, ordered[1:]):
            if int(previous.locator.end_line or 0) >= int(
                current.locator.start_line or 0
            ):
                raise ValueError(
                    "Overlapping evolvable atomic leaf ranges in "
                    f"{path}: {previous.leaf_id!r} and {current.leaf_id!r}"
                )


def index_workspace(root: Path) -> dict[str, AtomicLeaf]:
    leaves: dict[str, AtomicLeaf] = {}
    if not root.exists():
        return leaves
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in _IGNORED_PARTS for part in relative.parts):
            continue
        for leaf in index_file(root, path):
            if leaf.leaf_id in leaves:
                raise ValueError(
                    f"Duplicate atomic leaf id {leaf.leaf_id!r}: "
                    f"{leaves[leaf.leaf_id].locator.path} and {leaf.locator.path}"
                )
            leaves[leaf.leaf_id] = leaf
    _assert_disjoint_evolvable_ranges(leaves.values())
    return leaves


def diff_leaf_indexes(
    before: dict[str, AtomicLeaf], after: dict[str, AtomicLeaf]
) -> list[LeafChange]:
    changes: list[LeafChange] = []
    for leaf_id in sorted(before.keys() | after.keys()):
        old = before.get(leaf_id)
        new = after.get(leaf_id)
        if old is not None and new is not None and old.content_hash == new.content_hash:
            continue
        if old is None:
            assert new is not None
            kind = LeafChangeKind.ADDED
            component = new.component
            path = new.locator.path
        elif new is None:
            kind = LeafChangeKind.DELETED
            component = old.component
            path = old.locator.path
        else:
            kind = LeafChangeKind.MODIFIED
            component = new.component
            path = new.locator.path
        changes.append(
            LeafChange(
                leaf_id=leaf_id,
                kind=kind,
                component=component,
                path=path,
                before_hash=old.content_hash if old else None,
                after_hash=new.content_hash if new else None,
                mutability=(new or old).mutability,
            )
        )
    return changes


def diff_workspaces(before_root: Path, after_root: Path) -> list[LeafChange]:
    return diff_leaf_indexes(index_workspace(before_root), index_workspace(after_root))


def build_fixed_leaf_schema(root: Path) -> dict[str, AtomicLeaf]:
    """Split a Harness once and append stable virtual creation atoms."""
    leaves = index_workspace(root)
    for leaf_id, leaf in creation_leaves().items():
        if leaf_id in leaves:
            raise ValueError(f"Reserved creation leaf id already exists: {leaf_id}")
        leaves[leaf_id] = leaf
    return leaves


def materialize_fixed_leaf_index(
    schema: dict[str, AtomicLeaf],
    current: dict[str, AtomicLeaf],
) -> dict[str, AtomicLeaf]:
    """Refresh a fixed schema without allowing the leaf universe to change.

    Existing schema IDs use their current locator/hash when still present.
    Missing schema IDs remain visible as tombstones. Virtual creation atoms are
    immutable capabilities; post-schema concrete leaves are intentionally not
    exposed as new boundary dimensions.
    """
    materialized: dict[str, AtomicLeaf] = {}
    for leaf_id, schema_leaf in schema.items():
        if is_creation_leaf_id(leaf_id):
            materialized[leaf_id] = schema_leaf
            continue
        observed = current.get(leaf_id)
        if observed is not None:
            materialized[leaf_id] = observed
            continue
        materialized[leaf_id] = AtomicLeaf(
            leaf_id=schema_leaf.leaf_id,
            component=schema_leaf.component,
            leaf_type=schema_leaf.leaf_type,
            locator=schema_leaf.locator,
            content_hash=_hash_content({"missing": True}),
            mutability=schema_leaf.mutability,
            content_preview="(fixed leaf currently missing)",
        )
    return materialized


def diff_workspaces_against_schema(
    before_root: Path,
    after_root: Path,
    schema: dict[str, AtomicLeaf],
) -> list[LeafChange]:
    """Diff workspaces in the experiment's fixed atomic coordinate system.

    Concrete leaves absent from the initial schema are folded into the virtual
    creation atom for their component. Thus a created file does not enlarge the
    boundary universe in later iterations, while its subsequent modifications
    remain governed by the same create atom.
    """
    before = index_workspace(before_root)
    after = index_workspace(after_root)
    raw_changes = diff_leaf_indexes(before, after)
    fixed_ids = {
        leaf_id for leaf_id in schema if not is_creation_leaf_id(leaf_id)
    }
    changes: list[LeafChange] = []
    created_groups: dict[str, list[LeafChange]] = {}
    for change in raw_changes:
        if change.leaf_id in fixed_ids:
            changes.append(change)
            continue
        owner = creation_leaf_id(change.component)
        if owner not in schema:
            # Fail closed for schemas written before creation atoms existed.
            changes.append(change)
            continue
        created_groups.setdefault(owner, []).append(change)

    for owner, owned_changes in sorted(created_groups.items()):
        kinds = {change.kind for change in owned_changes}
        if kinds == {LeafChangeKind.ADDED}:
            kind = LeafChangeKind.ADDED
        elif kinds == {LeafChangeKind.DELETED}:
            kind = LeafChangeKind.DELETED
        else:
            kind = LeafChangeKind.MODIFIED
        schema_leaf = schema[owner]
        paths = sorted({change.path for change in owned_changes})
        before_payload = sorted(
            (leaf_id, leaf.content_hash)
            for leaf_id, leaf in before.items()
            if leaf_id not in fixed_ids and leaf.component == schema_leaf.component
        )
        after_payload = sorted(
            (leaf_id, leaf.content_hash)
            for leaf_id, leaf in after.items()
            if leaf_id not in fixed_ids and leaf.component == schema_leaf.component
        )
        changes.append(
            LeafChange(
                leaf_id=owner,
                kind=kind,
                component=schema_leaf.component,
                path=paths[0] if len(paths) == 1 else ", ".join(paths[:3]),
                before_hash=_hash_content(before_payload) if before_payload else None,
                after_hash=_hash_content(after_payload) if after_payload else None,
                mutability=LeafMutability.EVOLVABLE,
            )
        )
    return sorted(changes, key=lambda change: change.leaf_id)


def serialize_leaf_index(leaves: dict[str, AtomicLeaf]) -> dict[str, Any]:
    return {
        "version": "0.5",
        "leaves": [leaves[leaf_id].to_dict() for leaf_id in sorted(leaves)],
    }


def deserialize_leaf_index(payload: dict[str, Any]) -> dict[str, AtomicLeaf]:
    leaves: dict[str, AtomicLeaf] = {}
    for item in payload.get("leaves", []) or []:
        locator = item.get("locator", {}) or {}
        leaf = AtomicLeaf(
            leaf_id=str(item["leaf_id"]),
            component=ComponentKind(item["component"]),
            leaf_type=str(item["leaf_type"]),
            locator=SourceLocator(
                path=str(locator.get("path", "")),
                kind=str(locator.get("kind", "")),
                selector=str(locator.get("selector", "")),
                start_line=locator.get("start_line"),
                end_line=locator.get("end_line"),
            ),
            content_hash=str(item.get("content_hash", "")),
            mutability=LeafMutability(
                item.get("mutability", LeafMutability.EVOLVABLE)
            ),
            content_preview=str(item.get("content_preview", "")),
        )
        if leaf.leaf_id in leaves:
            raise ValueError(f"Duplicate atomic leaf id in schema: {leaf.leaf_id}")
        leaves[leaf.leaf_id] = leaf
    return leaves
