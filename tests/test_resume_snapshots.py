from pathlib import Path

import evolve


def test_resume_archives_only_future_workspace_derived_snapshots(tmp_path):
    exp_dir = tmp_path / "experiment"
    current_input = exp_dir / "runs" / "iteration_002" / "input"
    future_input = exp_dir / "runs" / "iteration_003" / "input"
    current_input.mkdir(parents=True)
    future_input.mkdir(parents=True)
    current_input.joinpath("workspace").mkdir()
    current_input.joinpath("workspace", "state.txt").write_text("current")
    future_input.joinpath("workspace").mkdir()
    future_input.joinpath("workspace", "state.txt").write_text("stale")
    future_input.joinpath("atomic_leaves.json").write_text("{}")
    benchmark = future_input / "benchmark" / "job" / "result.txt"
    benchmark.parent.mkdir(parents=True)
    benchmark.write_text("keep evaluation")

    archived = evolve.archive_future_iteration_snapshots(exp_dir, 2)

    assert current_input.joinpath("workspace", "state.txt").read_text() == "current"
    assert not future_input.joinpath("workspace").exists()
    assert not future_input.joinpath("atomic_leaves.json").exists()
    assert benchmark.read_text() == "keep evaluation"
    assert {path.name for path in archived} == {"workspace", "atomic_leaves.json"}
    archive_root = future_input / "stale_resume_snapshots"
    assert archive_root.joinpath("resume_from_002_001", "workspace", "state.txt").read_text() == "stale"


def test_resume_snapshot_archive_is_recoverable_and_versioned(tmp_path):
    exp_dir = tmp_path / "experiment"
    future_input = exp_dir / "runs" / "iteration_003" / "input"
    future_input.mkdir(parents=True)
    for value in ("first", "second"):
        future_input.joinpath("workspace").mkdir()
        future_input.joinpath("workspace", "state.txt").write_text(value)
        evolve.archive_future_iteration_snapshots(exp_dir, 2)

    archive_root = future_input / "stale_resume_snapshots"
    assert archive_root.joinpath("resume_from_002_001", "workspace", "state.txt").read_text() == "first"
    assert archive_root.joinpath("resume_from_002_002", "workspace", "state.txt").read_text() == "second"
