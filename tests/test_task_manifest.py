import tempfile
import unittest
from pathlib import Path

import yaml

from benchmarks.task_manifest import (
    TaskBatchScheduler,
    assert_matching_formal_task_ids,
    formal_task_ids,
    load_task_manifest,
    rollback_task_schedule,
)


class TaskManifestTests(unittest.TestCase):
    def _manifest(self, root: Path, *, stream_size: int = 10) -> Path:
        tasks = []
        for index in range(stream_size + 4):
            path = root / f"game-{index}.tw-pddl"
            path.write_text("game", encoding="utf-8")
            tasks.append(path)
        manifest = root / "tasks.yaml"
        document = {
            "schema_version": 1,
            "dataset": "alfworld",
            "partitions": {
                "stream": [
                    {
                        "id": f"stream-{index}",
                        "split": "eval_in_distribution",
                        "game_file": path.name,
                    }
                    for index, path in enumerate(tasks[:stream_size])
                ],
                "probation": [
                    {
                        "id": "probation-0",
                        "split": "eval_out_of_distribution",
                        "game_file": tasks[stream_size].name,
                    },
                    {
                        "id": "probation-1",
                        "split": "eval_in_distribution",
                        "game_file": tasks[stream_size + 1].name,
                    },
                ],
                "heldout": [
                    {
                        "id": "heldout-0",
                        "split": "eval_out_of_distribution",
                        "game_file": tasks[stream_size + 2].name,
                    },
                    {
                        "id": "heldout-1",
                        "split": "eval_in_distribution",
                        "game_file": tasks[stream_size + 3].name,
                    },
                ],
            },
        }
        manifest.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        return manifest

    def test_exact_stream_batches_and_independent_partitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root)
            scheduler = TaskBatchScheduler(
                root / "experiment",
                {"manifest_path": str(manifest), "batch_size": 5},
                project_dir=root,
            )

            baseline = scheduler.reserve(1, active_candidate=False)
            self.assertEqual(baseline.role, "probation_baseline")
            self.assertEqual(baseline.cursor_after, 0)
            baseline_stats = {
                "pass_rate": 0.5,
                "task_results": {"probation-a": "pass", "probation-b": "fail"},
            }
            scheduler.mark_completed(baseline, root, baseline_stats)
            scheduler.record_probation_baseline(baseline, baseline_stats, source="champion")

            first = scheduler.reserve(2, active_candidate=False)
            self.assertEqual(first.role, "stream")
            self.assertEqual(len(first.tasks), 5)
            self.assertEqual((first.cursor_before, first.cursor_after), (0, 5))
            self.assertEqual(
                scheduler.reserve(2, active_candidate=False).tasks, first.tasks
            )

            probation = scheduler.reserve(3, active_candidate=True)
            self.assertEqual(probation.role, "probation")
            self.assertEqual((probation.cursor_before, probation.cursor_after), (5, 5))
            self.assertTrue(
                set(task.id for task in probation.tasks).isdisjoint(
                    task.id for task in first.tasks
                )
            )

            second = scheduler.reserve(4, active_candidate=False)
            self.assertEqual((second.cursor_before, second.cursor_after), (5, 10))
            heldout = scheduler.reserve(5, active_candidate=False)
            self.assertTrue(heldout.terminal)
            self.assertEqual(heldout.cursor_after, 10)
            scheduler.mark_completed(heldout, root, baseline_stats)
            with self.assertRaises(StopIteration):
                scheduler.reserve(6, active_candidate=False)

    def test_rollback_rewinds_cursor_and_iteration_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root)
            exp_dir = root / "experiment"
            scheduler = TaskBatchScheduler(
                exp_dir,
                {"manifest_path": str(manifest), "batch_size": 5},
                project_dir=root,
            )
            baseline = scheduler.reserve(1, active_candidate=False)
            stats = {"pass_rate": 0.0, "task_results": {}}
            scheduler.mark_completed(baseline, root, stats)
            scheduler.record_probation_baseline(baseline, stats, source="champion")
            first = scheduler.reserve(2, active_candidate=False)
            scheduler.mark_completed(first, root, stats)
            scheduler.reserve(3, active_candidate=False)

            rollback_task_schedule(exp_dir, 3)
            resumed = TaskBatchScheduler(
                exp_dir,
                {"manifest_path": str(manifest), "batch_size": 5},
                project_dir=root,
            )
            self.assertEqual(resumed.state["stream_cursor"], 5)
            replacement = resumed.reserve(3, active_candidate=False)
            self.assertEqual(replacement.cursor_before, 5)
            self.assertFalse(replacement.reused)

    def test_skip_eval_rollback_preserves_completed_start_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root)
            exp_dir = root / "experiment"
            scheduler = TaskBatchScheduler(
                exp_dir,
                {"manifest_path": str(manifest), "batch_size": 5},
                project_dir=root,
            )
            baseline = scheduler.reserve(1, active_candidate=False)
            stats = {"pass_rate": 0.0, "task_results": {}}
            scheduler.mark_completed(baseline, root, stats)
            scheduler.record_probation_baseline(baseline, stats, source="champion")
            first = scheduler.reserve(2, active_candidate=False)
            scheduler.mark_completed(first, root, stats)
            scheduler.reserve(3, active_candidate=False)

            rollback_task_schedule(
                exp_dir, 2, preserve_start_reservation=True
            )
            resumed = TaskBatchScheduler(
                exp_dir,
                {"manifest_path": str(manifest), "batch_size": 5},
                project_dir=root,
            )

            reservation = resumed.reservation_for(2)
            self.assertIsNotNone(reservation)
            self.assertTrue(reservation.reused)
            self.assertEqual(
                resumed.state["reservations"]["2"]["status"], "completed"
            )
            self.assertEqual(resumed.state["stream_cursor"], 5)
            self.assertNotIn("3", resumed.state["reservations"])

    def test_manifest_is_immutable_after_scheduler_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root)
            exp_dir = root / "experiment"
            TaskBatchScheduler(
                exp_dir,
                {"manifest_path": str(manifest), "batch_size": 5},
                project_dir=root,
            )
            document = yaml.safe_load(manifest.read_text(encoding="utf-8"))
            document["seed"] = 99
            manifest.write_text(yaml.safe_dump(document), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "manifest changed"):
                TaskBatchScheduler(
                    exp_dir,
                    {"manifest_path": str(manifest), "batch_size": 5},
                    project_dir=root,
                )

    def test_twenty_sample_stream_batch_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root, stream_size=40)
            scheduler = TaskBatchScheduler(
                root / "experiment",
                {"manifest_path": str(manifest), "batch_size": 20},
                project_dir=root,
            )
            baseline = scheduler.reserve(1, active_candidate=False)
            stats = {"pass_rate": 0.0, "n_exception": 0, "task_results": {}}
            scheduler.mark_completed(baseline, root, stats)
            scheduler.record_probation_baseline(baseline, stats, source="champion")
            stream = scheduler.reserve(2, active_candidate=False)
            self.assertEqual(len(stream.tasks), 20)
            self.assertEqual((stream.cursor_before, stream.cursor_after), (0, 20))

    def test_terminal_bench_2_1_manifest_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "tb21.yaml"
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "dataset": "terminal-bench-2-1",
                        "partitions": {
                            "stream": [{"id": "path-tracing-reverse"}],
                            "probation": [],
                            "heldout": [],
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

            loaded = load_task_manifest(manifest)

            self.assertEqual(loaded.dataset, "terminal-bench-2-1")
            self.assertEqual(
                [task.id for task in loaded.partitions["stream"]],
                ["path-tracing-reverse"],
            )

    def test_heldout_evaluation_can_be_finalized_after_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root, stream_size=5)
            exp_dir = root / "experiment"
            config = {"manifest_path": str(manifest), "batch_size": 5}
            scheduler = TaskBatchScheduler(exp_dir, config, project_dir=root)
            baseline = scheduler.reserve(1, active_candidate=False)
            baseline_stats = {
                "pass_rate": 0.5,
                "n_pass": 1,
                "n_fail": 1,
                "n_exception": 0,
                "n_total": 2,
                "k": 1,
                "task_results": {"probation-0": "pass", "probation-1": "fail"},
                "timeout_tasks": [],
            }
            scheduler.mark_completed(baseline, root, baseline_stats)
            scheduler.record_probation_baseline(
                baseline, baseline_stats, source="champion"
            )
            stream = scheduler.reserve(2, active_candidate=False)
            scheduler.mark_completed(stream, root, baseline_stats)
            heldout = scheduler.reserve(3, active_candidate=False)
            heldout_stats = {
                **baseline_stats,
                "task_results": {"heldout-0": "pass", "heldout-1": "fail"},
            }

            scheduler.mark_evaluated(heldout, root, heldout_stats)
            rollback_task_schedule(
                exp_dir, 3, preserve_start_reservation=True
            )
            resumed = TaskBatchScheduler(exp_dir, config, project_dir=root)
            cached = resumed.evaluated_result_for(3)

            self.assertIsNotNone(cached)
            cached_job, cached_stats = cached
            self.assertEqual(cached_job, root.resolve())
            self.assertEqual(cached_stats, heldout_stats)
            self.assertEqual(
                resumed.state["reservations"]["3"]["status"], "evaluated"
            )
            with self.assertRaisesRegex(RuntimeError, "finalization is pending"):
                resumed.reserve(4, active_candidate=False)

            resumed.mark_completed(heldout, root, cached_stats)
            with self.assertRaises(StopIteration):
                resumed.reserve(4, active_candidate=False)

    def test_terminal_bench_cyclic_batches_wrap_and_reuse_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "terminal-tasks.yaml"
            task_ids = [f"task-{index:02d}" for index in range(19)]
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "dataset": "terminal-bench-2",
                        "partitions": {
                            "stream": [{"id": task_id} for task_id in task_ids],
                            "probation": [],
                            "heldout": [],
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            scheduler = TaskBatchScheduler(
                root / "experiment",
                {
                    "manifest_path": str(manifest),
                    "batch_size": 10,
                    "cyclic_stream": True,
                },
                project_dir=root,
            )

            first = scheduler.reserve(1, active_candidate=False)
            self.assertEqual(first.role, "probation_baseline")
            self.assertEqual([task.id for task in first.tasks], task_ids[:10])
            baseline_stats = {
                "pass_rate": 0.5,
                "n_exception": 0,
                "task_results": {},
            }
            scheduler.mark_completed(first, root, baseline_stats)
            scheduler.record_probation_baseline(
                first, baseline_stats, source="initial_champion"
            )

            second = scheduler.reserve(2, active_candidate=False)
            self.assertEqual(second.role, "stream")
            self.assertEqual(
                [task.id for task in second.tasks],
                task_ids[10:] + task_ids[:1],
            )
            self.assertEqual(second.cursor_after, 1)
            self.assertEqual(scheduler.state["stream_epoch"], 1)

    def test_manifest_stream_order_matches_legacy_ahe_formal_batches(self):
        manifest = (
            Path(__file__).resolve().parents[1]
            / "configs/terminal_bench/task-manifest-v2-1-cyclic-89.yaml"
        )
        loaded = load_task_manifest(manifest)
        task_ids = [task.id for task in loaded.partitions["stream"]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scheduler = TaskBatchScheduler(
                root / "experiment",
                {
                    "manifest_path": str(manifest),
                    "batch_size": 20,
                    "cyclic_stream": True,
                    "seed": "20260813",
                    "stream_order": "manifest",
                },
                project_dir=root,
            )

            for formal_iteration in range(1, 7):
                reservation = scheduler.reserve(
                    formal_iteration,
                    active_candidate=False,
                    formal_iteration=formal_iteration,
                )
                offset = ((formal_iteration - 1) * 20) % len(task_ids)
                expected = [
                    task_ids[(offset + index) % len(task_ids)]
                    for index in range(20)
                ]
                self.assertEqual(
                    [task.id for task in reservation.tasks], expected
                )

            self.assertEqual(scheduler.state["schedule_seed"], "20260813")
            self.assertEqual(scheduler.state["stream_order"], "manifest")

    def test_selected_discovery_does_not_shift_legacy_formal_order(self):
        manifest = (
            Path(__file__).resolve().parents[1]
            / "configs/terminal_bench/task-manifest-v2-1-cyclic-89.yaml"
        )
        task_ids = [
            task.id
            for task in load_task_manifest(manifest).partitions["stream"]
        ]
        config = {
            "manifest_path": str(manifest),
            "batch_size": 20,
            "cyclic_stream": True,
            "seed": "20260813",
            "stream_order": "manifest",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = TaskBatchScheduler(
                root / "selected", config, project_dir=root
            )
            for physical_iteration, probe_key in enumerate(
                ("probe:a", "probe:b"), start=1
            ):
                selected.reserve(
                    physical_iteration,
                    active_candidate=False,
                    selection_batch_size=4,
                    selection_probe_key=probe_key,
                    formal_iteration=0,
                )

            formal = selected.reserve(
                3,
                active_candidate=False,
                formal_iteration=1,
            )
            self.assertEqual(
                [task.id for task in formal.tasks], task_ids[:20]
            )
            self.assertEqual(selected.state["selection_cursor"], 8)
            self.assertEqual(selected.state["stream_cursor"], 20)

    def test_existing_seeded_schedule_rejects_stream_order_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root)
            exp_dir = root / "experiment"
            seeded_config = {
                "manifest_path": str(manifest),
                "batch_size": 5,
                "seed": "20260813",
            }
            scheduler = TaskBatchScheduler(
                exp_dir, seeded_config, project_dir=root
            )
            scheduler.reserve(1, active_candidate=False)

            with self.assertRaisesRegex(RuntimeError, "stream_order"):
                TaskBatchScheduler(
                    exp_dir,
                    {**seeded_config, "stream_order": "manifest"},
                    project_dir=root,
                )

    def test_seeded_selection_cursor_does_not_consume_formal_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "terminal-tasks.yaml"
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "dataset": "terminal-bench-2-1",
                        "partitions": {
                            "stream": [
                                {"id": f"task-{index:02d}"}
                                for index in range(10)
                            ],
                            "probation": [],
                            "heldout": [],
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            config = {
                "manifest_path": str(manifest),
                "batch_size": 5,
                "cyclic_stream": True,
                "seed": "20260813",
            }
            scheduler = TaskBatchScheduler(
                root / "experiment", config, project_dir=root
            )

            first = scheduler.reserve(
                1,
                active_candidate=False,
                selection_batch_size=2,
                formal_iteration=0,
            )
            self.assertEqual(first.schedule_phase, "selection")
            self.assertEqual(first.formal_iteration, 0)
            self.assertEqual(
                [task.id for task in first.tasks], ["task-00", "task-07"]
            )
            self.assertEqual(scheduler.state["selection_cursor"], 2)
            self.assertEqual(scheduler.state["stream_cursor"], 0)
            stats = {"pass_rate": 0.0, "n_exception": 0, "task_results": {}}
            scheduler.mark_completed(first, root, stats)
            scheduler.record_probation_baseline(
                first, stats, source="initial_champion"
            )

            second = scheduler.reserve(
                2,
                active_candidate=False,
                selection_batch_size=2,
                formal_iteration=0,
            )
            self.assertEqual(
                [task.id for task in second.tasks], ["task-02", "task-03"]
            )
            self.assertEqual(scheduler.state["selection_cursor"], 4)
            self.assertEqual(scheduler.state["stream_cursor"], 0)

            formal = scheduler.reserve(
                3,
                active_candidate=False,
                formal_iteration=1,
            )
            self.assertEqual(formal.schedule_phase, "formal")
            self.assertEqual(formal.formal_iteration, 1)
            self.assertEqual(
                [task.id for task in formal.tasks],
                ["task-00", "task-07", "task-02", "task-03", "task-01"],
            )
            self.assertEqual(scheduler.state["selection_cursor"], 4)
            self.assertEqual(scheduler.state["stream_cursor"], 5)

            resumed = TaskBatchScheduler(
                root / "experiment", config, project_dir=root
            )
            self.assertEqual(
                resumed.reservation_for(3).tasks,
                formal.tasks,
            )

    def test_formal_batches_match_after_selected_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "terminal-tasks.yaml"
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "dataset": "terminal-bench-2-1",
                        "partitions": {
                            "stream": [
                                {"id": f"task-{index:02d}"}
                                for index in range(29)
                            ],
                            "probation": [],
                            "heldout": [],
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            config = {
                "manifest_path": str(manifest),
                "batch_size": 5,
                "cyclic_stream": True,
                "seed": "20260813",
            }
            exp_dirs = [root / name for name in ("selected", "random", "fixed", "dynamic")]
            schedulers = [
                TaskBatchScheduler(exp_dir, config, project_dir=root)
                for exp_dir in exp_dirs
            ]
            stats = {"pass_rate": 0.0, "n_exception": 0, "task_results": {}}
            selected = schedulers[0]
            for iteration in range(1, 24):
                reservation = selected.reserve(
                    iteration,
                    active_candidate=False,
                    selection_batch_size=2,
                    formal_iteration=0,
                )
                if iteration == 1:
                    selected.mark_completed(reservation, root, stats)
                    selected.record_probation_baseline(
                        reservation, stats, source="initial_champion"
                    )

            for formal_iteration in range(1, 4):
                selected.reserve(
                    23 + formal_iteration,
                    active_candidate=False,
                    formal_iteration=formal_iteration,
                )
                for scheduler in schedulers[1:]:
                    reservation = scheduler.reserve(
                        formal_iteration,
                        active_candidate=False,
                        formal_iteration=formal_iteration,
                    )
                    if formal_iteration == 1:
                        scheduler.mark_completed(reservation, root, stats)
                        scheduler.record_probation_baseline(
                            reservation, stats, source="initial_champion"
                        )

            assert_matching_formal_task_ids(exp_dirs)
            expected = formal_task_ids(exp_dirs[0])
            self.assertEqual(set(expected), {1, 2, 3})
            for exp_dir in exp_dirs[1:]:
                self.assertEqual(formal_task_ids(exp_dir), expected)

    def test_leaf_probe_task_samples_are_seeded_reproducible_and_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "terminal-tasks.yaml"
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "dataset": "terminal-bench-2-1",
                        "partitions": {
                            "stream": [
                                {"id": f"task-{index:02d}"}
                                for index in range(30)
                            ],
                            "probation": [],
                            "heldout": [],
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            config = {
                "manifest_path": str(manifest),
                "batch_size": 20,
                "cyclic_stream": True,
                "seed": "20260813",
            }
            first = TaskBatchScheduler(root / "first", config, project_dir=root)
            replay = TaskBatchScheduler(root / "replay", config, project_dir=root)
            other = TaskBatchScheduler(root / "other", config, project_dir=root)

            a = first.reserve(
                1,
                active_candidate=False,
                selection_batch_size=4,
                selection_probe_key="probe_unit:leaf:a",
            )
            a_replay = replay.reserve(
                1,
                active_candidate=False,
                selection_batch_size=4,
                selection_probe_key="probe_unit:leaf:a",
            )
            b = other.reserve(
                1,
                active_candidate=False,
                selection_batch_size=4,
                selection_probe_key="probe_unit:leaf:b",
            )

            self.assertEqual([task.id for task in a.tasks], [task.id for task in a_replay.tasks])
            self.assertNotEqual([task.id for task in a.tasks], [task.id for task in b.tasks])
            self.assertEqual(len(a.tasks), 4)

    def test_formal_batch_comparison_rejects_schedule_seed_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "terminal-tasks.yaml"
            manifest.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "dataset": "terminal-bench-2-1",
                        "partitions": {
                            "stream": [
                                {"id": f"task-{index:02d}"}
                                for index in range(10)
                            ],
                            "probation": [],
                            "heldout": [],
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            exp_dirs = [root / "seed-a", root / "seed-b"]
            for exp_dir, seed in zip(exp_dirs, ("20260813", "other-seed")):
                scheduler = TaskBatchScheduler(
                    exp_dir,
                    {
                        "manifest_path": str(manifest),
                        "batch_size": 5,
                        "cyclic_stream": True,
                        "seed": seed,
                    },
                    project_dir=root,
                )
                scheduler.reserve(
                    1, active_candidate=False, formal_iteration=1
                )

            with self.assertRaisesRegex(RuntimeError, "schedule seed mismatch"):
                assert_matching_formal_task_ids(exp_dirs)

    def test_partitions_must_be_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(root)
            document = yaml.safe_load(manifest.read_text(encoding="utf-8"))
            document["partitions"]["heldout"][0] = document["partitions"]["stream"][0]
            manifest.write_text(yaml.safe_dump(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_task_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
