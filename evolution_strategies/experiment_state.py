"""Version selection and recoverable workspace state for evolution runs."""

from __future__ import annotations

import collections
import json
import shutil
from pathlib import Path
from typing import Any


def load_best_ever(exp_dir: Path) -> dict[str, Any] | None:
    path = exp_dir / "best_ever.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_best_ever(exp_dir: Path, best: dict[str, Any]) -> None:
    (exp_dir / "best_ever.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def update_best_ever(
    exp_dir: Path, iteration: int, stats: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Update the best observed score and report whether it changed."""
    current = load_best_ever(exp_dir)
    pass_rate = float(stats["pass_rate"])
    if current is not None and pass_rate <= current.get(
        "pass_rate", current.get("capability_rate", 0)
    ):
        return current, False

    k = int(stats.get("k", 1))
    n_total = stats["n_pass"] + stats["n_fail"] + stats["n_exception"]
    best: dict[str, Any] = {
        "iteration": iteration,
        "pass_rate": pass_rate,
        "k": k,
    }
    if k > 1:
        per_task_rollouts = stats.get("per_task_rollouts", {})
        task_results = stats.get("task_results", {})
        pass_count_dist: collections.Counter[Any] = collections.Counter()
        for task, result in task_results.items():
            if result == "pass":
                pass_count_dist[k] += 1
            elif result == "exception":
                pass_count_dist["exception"] += 1
            else:
                pass_count_dist[per_task_rollouts.get(task, {}).get("n_pass", 0)] += 1
        tasks_entry: dict[str, Any] = {"total": n_total}
        for index in range(k, -1, -1):
            tasks_entry[f"passed_{index}_of_{k}"] = pass_count_dist.get(index, 0)
        tasks_entry["all_exception"] = pass_count_dist.get("exception", 0)
        best["tasks"] = tasks_entry
        trial_stats = stats.get("trial_stats", {})
        if trial_stats:
            best["trials"] = {
                "total": trial_stats["n_total"],
                "pass": trial_stats["n_pass"],
                "fail": trial_stats["n_fail"],
                "exception": trial_stats["n_exception"],
                "pass_rate": round(trial_stats["trial_pass_rate"], 4),
            }
        pass_at_k = stats.get("pass_at_k", {})
        if pass_at_k:
            best["pass_at"] = {
                index: round(value, 4)
                for index, value in pass_at_k["pass_at"].items()
            }
    else:
        best["tasks"] = {
            "total": n_total,
            "pass": stats["n_pass"],
            "fail": stats["n_fail"],
            "exception": stats["n_exception"],
        }
    save_best_ever(exp_dir, best)
    return best, True


def restore_workspace_snapshot(
    exp_dir: Path, workspace_dir: Path, iteration: int
) -> bool:
    """Recover the workspace from an iteration snapshot while preserving Git."""
    snapshot_dir = exp_dir / "runs" / f"iteration_{iteration:03d}" / "input" / "workspace"
    if not snapshot_dir.exists():
        snapshot_dir = exp_dir / "runs" / f"iteration_{iteration:03d}" / "workspace_snapshot"
    if not snapshot_dir.exists():
        return False

    git_dir = workspace_dir / ".git"
    git_backup = workspace_dir.parent / ".git_backup_rollback"
    if git_dir.exists():
        if git_backup.exists():
            shutil.rmtree(git_backup)
        shutil.move(str(git_dir), str(git_backup))

    for item in workspace_dir.iterdir():
        if item.name == ".git":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    for item in snapshot_dir.iterdir():
        destination = workspace_dir / item.name
        if item.is_dir():
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)
    if git_backup.exists():
        shutil.move(str(git_backup), str(git_dir))
    return True
