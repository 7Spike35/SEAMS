"""Offline checks for free-diff probe waves and the resulting replay artifact."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import evolve
from evolution_strategies import DynamicBoundaryController, LeafMutability, build_fixed_leaf_schema
from evolution_strategies.free_selection import reserve_probe_visits

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / "configs/seams.yaml")


@pytest.mark.parametrize("width,cover_all", [(5, False), (5, True), (1, False)],
                         ids=["five-plus-two", "stop-after-coverage", "serial"])
def test_probe_waves(tmp_path, monkeypatch, width, cover_all):
    monkeypatch.setattr(evolve, "EXPERIMENTS_DIR", tmp_path)
    cfg = evolve.load_config(CONFIG)
    selection = cfg["evolution_control"]["dynamic_boundary"]["initial_boundary"]["selection"]
    assert selection["strategy"] == "free_diff_attribution"
    if width == 1:
        selection["parallelism"] = 1
    assert selection["parallelism"] == width
    selection["pre_iterations"] = 7

    schema = build_fixed_leaf_schema(ROOT / "agents/code_agent_simple")
    leaves = sorted(k for k, v in schema.items() if v.mutability == LeafMutability.EVOLVABLE)
    capped, locked = leaves[:2]
    if cover_all:
        changes = [leaves[i::width] for i in range(width)]
    else:
        changes = [[leaf] for leaf in [capped, capped, locked, *leaves[2:6]]]

    launches, in_flight, counts = {}, set(), []

    def launch(args, **kwargs):
        path = Path(args[args.index("--config") + 1])
        meta = yaml.safe_load(path.read_text())["_free_initial_boundary_worker"]
        ordinal = meta["pre_iteration"]
        launches[ordinal] = meta
        in_flight.add(ordinal)
        counts.append(len(in_flight))

        def wait():
            in_flight.remove(ordinal)
            return 0

        return SimpleNamespace(wait=wait)

    def outcome(_worker, *, pre_iteration, evolvable_leaf_ids):
        crash = not cover_all and pre_iteration == 3
        return {
            "outcome": "hard_error" if crash else "neutral",
            "candidate_status": "rolled_back",
            "candidate_crashed": crash,
            "global_delta": None if crash else 0,
            "changed_leaf_ids": changes[pre_iteration - 1],
            "h0_fingerprint": "immutable-h0",
            "token_totals": {"total_tokens": pre_iteration, "input_tokens": 1},
            "token_usage_summary_path": f"tokens-{pre_iteration}.json",
        }

    monkeypatch.setattr(evolve.subprocess, "Popen", launch)
    monkeypatch.setattr(evolve, "_free_selection_worker_outcome", outcome)
    replay, name = evolve._run_free_initial_boundary_selection(cfg, CONFIG, experiment_name="waves")
    n = len(changes)
    assert counts == [i % width + 1 for i in range(n)]
    assert not in_flight
    if width == 5:
        suggested = [leaf for i in range(1, 6) for leaf in launches[i]["soft_frontier_leaf_ids"]]
        assert len(set(suggested)) == 15
    artifact = json.loads((tmp_path / name / "initial_boundary_selection.json").read_text())
    assert [w["pre_iteration"] for w in artifact["workers"]] == list(range(1, n + 1))
    assert artifact["selection"]["criteria"]["worker_concurrency"] == width
    assert artifact["selection_token_usage"]["totals"] == {
        "total_tokens": sum(range(1, n + 1)), "input_tokens": n,
    }
    coverage = artifact["coverage"]
    assert coverage["early_terminated"] is cover_all
    assert coverage["skipped_pre_iteration_ids"] == ([6, 7] if cover_all else [])
    if not cover_all:
        assert coverage["visit_capped_leaf_ids"] == [capped]
    for worker in artifact["workers"]:
        ordinal = worker["pre_iteration"]
        previous = (ordinal - 1) // width * width
        blocked = {capped} if previous >= 2 else set()
        if previous >= 3:
            blocked.add(locked)
        editable = set(leaves) - blocked
        assert set(launches[ordinal]["blocked_leaf_ids"]) == blocked
        assert set(worker["blocked_leaf_ids_at_launch"]) == blocked
        assert set(launches[ordinal]["editable_leaf_ids"]) == editable
        assert set(worker["editable_leaf_ids_at_launch"]) == editable

    controller = DynamicBoundaryController(replay, tmp_path / "formal")
    controller.initialize_or_reconcile(schema, iteration=1)
    assert controller.state["permanently_locked_leaf_ids"] == ([] if cover_all else [locked])
    assert controller.editable_leaf_ids == (set(leaves) if cover_all else set(leaves[:6]) - {locked})


def test_concurrent_reservations_reject_the_entire_conflicting_candidate(tmp_path):
    ledger = tmp_path / "visits.json"
    ledger.write_text('{"shared": 1}')

    def reserve(i):
        return reserve_probe_visits(ledger, ["shared", str(i)], visit_cap=2)

    with ThreadPoolExecutor(max_workers=5) as pool:
        conflicts = list(pool.map(reserve, range(5)))
    assert conflicts.count(["shared"]) == 4
    winner = conflicts.index([])
    assert json.loads(ledger.read_text()) == {"shared": 2, str(winner): 1}


def test_partial_resume_completes_the_original_wave(tmp_path, monkeypatch):
    monkeypatch.setattr(evolve, "EXPERIMENTS_DIR", tmp_path)
    cfg = evolve.load_config(CONFIG)
    selection = cfg["evolution_control"]["dynamic_boundary"]["initial_boundary"]["selection"]
    selection["pre_iterations"] = 6
    leaf = "system_rules:systemprompt.md#root"
    waves = []

    def outcome(_dir, *, pre_iteration, evolvable_leaf_ids):
        return {
            "outcome": "neutral" if pre_iteration <= 2 else "no_change",
            "changed_leaf_ids": [leaf] if pre_iteration <= 2 else [],
            "global_delta": 0,
            "candidate_status": "rolled_back",
            "h0_fingerprint": "seed",
            "token_usage_summary_path": "offline.json",
        }

    def run(wave, evolvable):
        waves.append([w["pre_iteration"] for w in wave])
        for worker in wave:
            Path(worker["log_path"]).touch()
            worker["outcome"] = outcome(
                None, pre_iteration=worker["pre_iteration"], evolvable_leaf_ids=evolvable
            )
        if len(waves) == 1:
            raise RuntimeError("interrupted after probe 2")
        meta = yaml.safe_load(Path(wave[0]["config_path"]).read_text())["_free_initial_boundary_worker"]
        assert json.loads(Path(meta["wave_visit_ledger"]).read_text()) == {leaf: 2}
        assert (leaf in meta["blocked_leaf_ids"]) == (wave[0]["pre_iteration"] == 6)

    monkeypatch.setattr(evolve, "_run_free_selection_wave", run)
    monkeypatch.setattr(evolve, "_free_selection_worker_outcome", outcome)
    with pytest.raises(RuntimeError, match="interrupted"):
        evolve.run_initial_boundary_selection(cfg, CONFIG, experiment_name="first")
    assert not (tmp_path / "first/initial_boundary_selection.json").exists()
    selection["resume"] = {
        "source_experiment_dir": str(tmp_path / "first"),
        "completed_pre_iterations": 2,
    }
    evolve.run_initial_boundary_selection(cfg, CONFIG, experiment_name="resumed")
    assert waves == [[1, 2, 3, 4, 5], [3, 4, 5], [6]]
