import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "agents"
    / "evolve_agent"
    / "tools"
    / "file_tools"
    / "atomic_leaf.py"
)
SPEC = importlib.util.spec_from_file_location("atomic_leaf_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
replace_explicit_leaf_body = MODULE.replace_explicit_leaf_body
replace_leaf_line_span = MODULE.replace_leaf_line_span
replace_markdown_section_body = MODULE.replace_markdown_section_body
validate_leaf_structure = MODULE.validate_leaf_structure


def test_replace_inventory_line_span():
    source = "first\nsecond\nthird\nfourth\n"

    updated = replace_leaf_line_span(
        source,
        start_line=2,
        end_line=3,
        new_body="new second\nnew third",
    )

    assert updated == "first\nnew second\nnew third\nfourth\n"


def test_replace_line_span_rejects_boundary_markers():
    try:
        replace_leaf_line_span(
            "first\nsecond\n",
            start_line=2,
            end_line=2,
            new_body="# che-leaf:other",
        )
    except ValueError as exc:
        assert "boundary markers" in str(exc)
    else:
        raise AssertionError("boundary markers should be rejected")


def test_replace_short_term_memory_section_preserves_heading():
    source = (
        "# Short-Term Memory\n"
        "\n"
        "Temporary context relevant to the current task.\n"
        "\n"
        "## Agent Added Memories\n"
    )

    updated = replace_markdown_section_body(
        source,
        start_line=1,
        end_line=4,
        new_body="Keep concise session-specific hypotheses and verify them.",
    )

    assert updated == (
        "# Short-Term Memory\n"
        "Keep concise session-specific hypotheses and verify them.\n"
        "## Agent Added Memories\n"
    )
    validate_leaf_structure(
        Path("ShortTermMEMORY.md"),
        locator_kind="markdown_section",
        original=source,
        updated=updated,
    )


def test_replace_empty_short_term_memory_section_adds_body():
    source = "# Short-Term Memory\n\n## Agent Added Memories\n"

    updated = replace_markdown_section_body(
        source,
        start_line=3,
        end_line=3,
        new_body="Record only reusable within-trial state.",
    )

    assert updated == (
        "# Short-Term Memory\n\n"
        "## Agent Added Memories\n"
        "Record only reusable within-trial state.\n"
    )


def test_replace_markdown_section_accepts_same_heading_but_rejects_rename():
    source = "# Short-Term Memory\nOld guidance.\n"

    updated = replace_markdown_section_body(
        source,
        start_line=1,
        end_line=2,
        new_body="# Short-Term Memory\nNew guidance.",
    )
    assert updated == "# Short-Term Memory\nNew guidance.\n"

    try:
        replace_markdown_section_body(
            source,
            start_line=1,
            end_line=2,
            new_body="# Renamed Memory\nNew guidance.",
        )
    except ValueError as exc:
        assert "preserve the selected section heading" in str(exc)
    else:
        raise AssertionError("renaming the selected heading should be rejected")


def test_replace_explicit_yaml_leaf_preserves_markers_and_indentation():
    source = (
        "action:\n"
        "  # che-leaf: tool.action.guidance\n"
        "  description: old\n"
        "  # /che-leaf\n"
        "required: true\n"
    )

    updated = replace_explicit_leaf_body(
        source,
        "tool.action.guidance",
        "description: >-\n  First rule.\n  Second rule.",
    )

    assert "  # che-leaf: tool.action.guidance\n" in updated
    assert "  # /che-leaf\n" in updated
    assert "  description: >-\n    First rule.\n    Second rule.\n" in updated
    assert updated.endswith("required: true\n")


def test_replace_explicit_markdown_leaf_does_not_accept_marker_in_body():
    source = (
        "<!-- che-leaf: memory.rule -->\n"
        "Old rule.\n"
        "<!-- /che-leaf -->\n"
    )

    updated = replace_explicit_leaf_body(source, "memory.rule", "New rule.")

    assert updated == (
        "<!-- che-leaf: memory.rule -->\n"
        "New rule.\n"
        "<!-- /che-leaf -->\n"
    )

    try:
        replace_explicit_leaf_body(
            source,
            "memory.rule",
            "<!-- che-leaf: another.rule -->\nNew rule.",
        )
    except ValueError as exc:
        assert "boundary markers" in str(exc)
    else:
        raise AssertionError("nested boundary markers should be rejected")


def test_markdown_atomic_edit_rejects_new_or_renamed_headings():
    original = "# Long-term memory\n\nExisting guidance.\n"

    for updated in (
        "# Long-term memory\n\n## New task pattern\nGuidance.\n",
        "# Renamed memory\n\nExisting guidance.\n",
    ):
        try:
            validate_leaf_structure(
                Path("LongTermMEMORY.md"),
                locator_kind="markdown_section",
                original=original,
                updated=updated,
            )
        except ValueError as exc:
            assert "heading structure" in str(exc)
        else:
            raise AssertionError("heading structure changes should be rejected")


def test_markdown_atomic_edit_allows_body_only_change():
    validate_leaf_structure(
        Path("LongTermMEMORY.md"),
        locator_kind="markdown_section",
        original="# Long-term memory\n\nExisting guidance.\n",
        updated="# Long-term memory\n\nCompact reusable guidance.\n",
    )


def test_python_atomic_edit_preserves_top_level_symbol_inventory():
    original = "def run():\n    return 1\n"
    validate_leaf_structure(
        Path("tools/run.py"),
        locator_kind="python_symbol",
        original=original,
        updated="def run():\n    return 2\n",
    )

    try:
        validate_leaf_structure(
            Path("tools/run.py"),
            locator_kind="python_symbol",
            original=original,
            updated=original + "\ndef helper():\n    return 2\n",
        )
    except ValueError as exc:
        assert "top-level" in str(exc)
    else:
        raise AssertionError("new top-level symbols should be rejected")


def test_yaml_atomic_edit_changes_only_selected_top_level_domain():
    original = (
        "type: agent\n"
        "tools:\n"
        "- name: shell\n"
        "tracers:\n"
        "- import: stable.Tracer\n"
    )
    validate_leaf_structure(
        Path("code_agent.yaml"),
        locator_kind="yaml_top_level",
        selector="$.tools",
        original=original,
        updated=original.replace("name: shell", "name: safer_shell"),
    )

    invalid = original.replace(
        "tools:\n- name: shell\n",
        "tools:\n- name: shell\nmiddlewares:\n- import: guard.Middleware\n",
    )
    try:
        validate_leaf_structure(
            Path("code_agent.yaml"),
            locator_kind="yaml_top_level",
            selector="$.tools",
            original=original,
            updated=invalid,
        )
    except ValueError as exc:
        assert "top-level key inventory" in str(exc)
    else:
        raise AssertionError("sibling YAML domains should be rejected")


def test_yaml_atomic_edit_rejects_duplicate_top_level_keys():
    original = "tools:\n- name: shell\ntracers: []\n"
    invalid = "tools:\n- name: shell\ntools:\n- name: other\ntracers: []\n"

    try:
        validate_leaf_structure(
            Path("code_agent.yaml"),
            locator_kind="yaml_top_level",
            selector="$.tools",
            original=original,
            updated=invalid,
        )
    except ValueError as exc:
        assert "duplicate keys" in str(exc)
    else:
        raise AssertionError("duplicate YAML keys should be rejected")


def test_replace_explicit_leaf_rejects_missing_or_duplicate_marker():
    source = (
        "# che-leaf: duplicate\nA\n# /che-leaf\n"
        "# che-leaf: duplicate\nB\n# /che-leaf\n"
    )

    try:
        replace_explicit_leaf_body(source, "duplicate", "replacement")
    except ValueError as exc:
        assert "exactly one" in str(exc)
    else:
        raise AssertionError("duplicate marker should be rejected")
