import json
import tempfile
import unittest
from pathlib import Path

from evolution_strategies.batch_trajectory import write_batch_trajectory_environment


class BatchTrajectoryEnvironmentTests(unittest.TestCase):
    def test_collects_complete_batch_without_diagnosis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            iteration_dir = root / "runs" / "iteration_002"
            job_dir = iteration_dir / "input" / "benchmark" / "job"
            passing = job_dir / "task-a__r0000001"
            failing = job_dir / "task-b__r0000001"
            for trial in (passing, failing):
                (trial / "agent").mkdir(parents=True)
                (trial / "verifier").mkdir()
                (trial / "result.json").write_text(
                    json.dumps({"reward": 1 if trial == passing else 0}),
                    encoding="utf-8",
                )
                (trial / "episode.json").write_text("{}", encoding="utf-8")
            (passing / "agent" / "nexau_in_memory_tracer.cleaned.json").write_text(
                json.dumps({"messages": ["pass trace"]}), encoding="utf-8"
            )
            (failing / "agent" / "nexau_in_memory_tracer.json").write_text(
                json.dumps({"messages": ["fail trace"]}), encoding="utf-8"
            )
            (failing / "exception.txt").write_text("boom", encoding="utf-8")

            environment = write_batch_trajectory_environment(
                iteration_dir=iteration_dir,
                job_dir=job_dir,
                iteration=2,
                task_results={"task-a": "pass", "task-b": "exception"},
                timeout_tasks={"task-b"},
                evaluation_role="stream",
            )

            manifest = json.loads(
                (environment / "manifest.json").read_text(encoding="utf-8")
            )
            records = [
                json.loads(line)
                for line in (environment / "trajectories.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            catalog = json.loads(
                (environment / "catalog.json").read_text(encoding="utf-8")
            )
            views = [
                json.loads(line)
                for line in (environment / "views.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(manifest["rollout_count"], 2)
            self.assertIsNone(manifest["diagnosis"])
            self.assertEqual(manifest["catalog_file"], "catalog.json")
            self.assertEqual(manifest["views_file"], "views.jsonl")
            self.assertEqual(catalog["record_count"], 2)
            self.assertEqual(len(views), 2)
            self.assertEqual(
                {item["record_id"] for item in views},
                {"rollout-0001", "rollout-0002"},
            )
            self.assertEqual({item["task_name"] for item in records}, {"task-a", "task-b"})
            failed = next(item for item in records if item["task_name"] == "task-b")
            self.assertTrue(failed["timed_out"])
            self.assertEqual(failed["trajectory"]["messages"], ["fail trace"])
            self.assertEqual(failed["exception"], "boom")


if __name__ == "__main__":
    unittest.main()
