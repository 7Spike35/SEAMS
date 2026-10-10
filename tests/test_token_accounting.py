import json
import tempfile
import unittest
from pathlib import Path

from token_accounting import collect_iteration_token_usage, usage_from_cleaned_trace
from trace_converter import _sum_token_usage


class TokenAccountingTests(unittest.TestCase):
    def test_normalizes_openai_and_reasoning_usage(self):
        observations = [
            {
                "type": "GENERATION",
                "output": {
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 40,
                        "total_tokens": 140,
                        "completion_tokens_details": {"reasoning_tokens": 25},
                        "prompt_tokens_details": {"cached_tokens": 60},
                    }
                },
            }
        ]
        usage = _sum_token_usage(observations)
        self.assertEqual(usage["prompt_tokens"], 100)
        self.assertEqual(usage["completion_tokens"], 40)
        self.assertEqual(usage["reasoning_tokens"], 25)
        self.assertEqual(usage["cache_read_tokens"], 60)
        self.assertEqual(usage["total_tokens"], 140)

    def test_total_only_old_trace_remains_usable(self):
        usage, quality = usage_from_cleaned_trace({"total_tokens": 321})
        self.assertEqual(usage["total_tokens"], 321)
        self.assertEqual(quality, "total_only")

    def test_collection_is_idempotent_and_grouped_by_benchmark_model_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "experiment"
            iteration = exp / "runs" / "iteration_001"
            actor = iteration / "input" / "benchmark" / "job" / "task-a__abc123" / "agent"
            evolve = iteration / "evolve"
            boundary = evolve / "boundary"
            full = (
                exp
                / "periodic_full_evaluation"
                / "iteration_001"
                / "benchmark"
                / "job"
                / "task-a__full"
                / "agent"
            )
            actor.mkdir(parents=True)
            evolve.mkdir(parents=True)
            boundary.mkdir(parents=True)
            full.mkdir(parents=True)
            trace = {
                "model": "model-a",
                "token_usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
            (actor / "nexau_in_memory_tracer.cleaned.json").write_text(json.dumps(trace))
            (evolve / "nexau_in_memory_tracer.cleaned.json").write_text(json.dumps(trace))
            (boundary / "nexau_in_memory_tracer.cleaned.json").write_text(
                json.dumps(trace)
            )
            (full / "nexau_in_memory_tracer.cleaned.json").write_text(json.dumps(trace))
            config = {
                "path": "/datasets/bench-a",
                "llm": {"model": "fallback"},
            }

            first = collect_iteration_token_usage(
                config=config, exp_dir=exp, iteration_dir=iteration, iteration=1
            )
            second = collect_iteration_token_usage(
                config=config, exp_dir=exp, iteration_dir=iteration, iteration=1
            )

            self.assertEqual(first["totals"]["total_tokens"], 60)
            self.assertEqual(second["totals"]["total_tokens"], 60)
            self.assertEqual(second["record_count"], 4)
            self.assertEqual(
                {row["formal_iteration"] for row in second["groups"]}, {1}
            )
            self.assertEqual(
                {row["phase"] for row in second["groups"]},
                {"actor", "evolve", "boundary_review", "full_evaluation"},
            )

    def test_selection_schedule_marks_free_pre_iteration_as_non_formal(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "experiment"
            iteration = exp / "runs" / "iteration_001"
            actor = (
                iteration
                / "input/benchmark/job/task-a__abc123/agent"
            )
            actor.mkdir(parents=True)
            (actor / "nexau_in_memory_tracer.cleaned.json").write_text(
                json.dumps({"total_tokens": 10}), encoding="utf-8"
            )
            (exp / "task_schedule.json").write_text(
                json.dumps(
                    {
                        "reservations": {
                            "1": {
                                "schedule_phase": "selection",
                                "formal_iteration": 0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            summary = collect_iteration_token_usage(
                config={"path": "/datasets/bench-a"},
                exp_dir=exp,
                iteration_dir=iteration,
                iteration=1,
            )

            self.assertEqual(
                {row["formal_iteration"] for row in summary["groups"]}, {0}
            )


if __name__ == "__main__":
    unittest.main()
