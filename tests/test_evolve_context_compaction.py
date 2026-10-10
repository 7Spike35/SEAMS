import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents/evolve_agent"))

from middleware.context_compaction import ContextCompactionMiddleware
from nexau.archs.main_sub.execution.hooks import BeforeModelHookInput, ModelCallParams
from nexau.archs.llm.llm_config import LLMConfig
from nexau.core.messages import Message, Role, TextBlock, ToolResultBlock, ToolUseBlock


class CharacterCounter:
    def count_tokens(self, messages, tools=None):
        return sum(len(m.model_dump_json()) for m in messages) // 4 + len(str(tools or [])) // 4


class EvolveContextCompactionTests(unittest.TestCase):
    def setUp(self):
        self.counter = CharacterCounter()
        self.middleware = ContextCompactionMiddleware(
            token_counter=self.counter, max_context_tokens=5000,
            keep_iterations=2, threshold=0.75,
        )
        self.state = SimpleNamespace(run_id="run-1")
        self.messages = [
            Message(role=Role.SYSTEM, content=[TextBlock(text="Respect the boundary.")]),
            Message.user("Improve this batch."),
        ]
        for i in range(25):
            self.messages.extend([
                Message(role=Role.ASSISTANT, content=[
                    TextBlock(text="analysis " * 120),
                    ToolUseBlock(id=f"call-{i}", name="replace", input={"text": "code " * 120}),
                ]),
                Message(role=Role.TOOL, content=[
                    ToolResultBlock(tool_use_id=f"call-{i}", content="done " * 120),
                ]),
            ])
        self.params = ModelCallParams(
            messages=self.messages, max_tokens=8192, force_stop_reason=None,
            agent_state=self.state, tool_call_mode="openai", tools=[], api_params={},
        )
        self.middleware.wrap_model_call(self.params, lambda params: "response")

    def hook(self, state=None):
        return BeforeModelHookInput(
            agent_state=state or self.state, max_iterations=500,
            current_iteration=26, messages=self.messages,
        )

    def test_assistant_and_tool_arguments_get_compacted_before_local_stop(self):
        regular = self.middleware.compaction_strategy.compact(self.messages)
        self.assertGreater(self.counter.count_tokens(regular), 5000)
        summaries = Mock(return_value="Preserve the current changes and finish testing.")
        with patch.object(self.middleware, "_build_emergency_summarize_fn", return_value=summaries):
            result = self.middleware.before_model(self.hook())
        self.assertLess(self.counter.count_tokens(result.messages), 5000)
        self.assertEqual(summaries.call_count, 3)
        self.assertIn(self.messages[0], result.messages)
        self.assertIn(self.messages[1], result.messages)
        self.assertEqual(result.messages[-2:], self.messages[-2:])
        self.assertEqual(len(self.messages), 52)
        self.assertEqual(self.messages[3].content[0].content, "done " * 120)

    def test_disabled_emergency_keeps_regular_compaction(self):
        self.middleware.emergency_compact_enabled = False
        with patch.object(self.middleware, "_build_emergency_summarize_fn") as summary:
            result = self.middleware.before_model(self.hook())
        summary.assert_not_called()
        self.assertGreater(self.counter.count_tokens(result.messages), 5000)

    def test_previous_run_client_is_not_reused(self):
        with patch.object(self.middleware, "_build_emergency_summarize_fn") as summary:
            self.middleware.before_model(self.hook(SimpleNamespace(run_id="run-2")))
        summary.assert_not_called()

    def test_small_context_does_not_summarize(self):
        self.messages = self.messages[:4]
        with patch.object(self.middleware, "_build_emergency_summarize_fn") as summary:
            result = self.middleware.before_model(self.hook())
        summary.assert_not_called()
        self.assertIsNone(result.messages)

    def test_nonshrinking_summary_does_not_replace_history(self):
        with patch.object(self.middleware, "_build_emergency_summarize_fn"), patch.object(
            self.middleware.emergency_compaction_strategy, "compact", return_value=self.messages
        ):
            result = self.middleware.before_model(self.hook())
        self.assertEqual(result.messages, self.middleware.compaction_strategy.compact(self.messages))

    def test_provider_overflow_still_retries_with_emergency_summary(self):
        call = Mock(side_effect=[RuntimeError("maximum context length exceeded"), "ok"])
        with patch.object(self.middleware, "_build_emergency_summarize_fn", return_value=lambda *args: "summary"):
            result = self.middleware.wrap_model_call(self.params, call)
        self.assertEqual(result, "ok")
        self.assertEqual(call.call_count, 2)
        self.assertLess(self.counter.count_tokens(call.call_args.args[0].messages), 5000)

    def test_failed_merge_preserves_both_completed_summaries(self):
        summaries = Mock(side_effect=["First findings", "Latest edits", RuntimeError("No response content or tool calls")])
        with patch.object(self.middleware, "_build_emergency_summarize_fn", return_value=summaries):
            result = self.middleware.before_model(self.hook())
        text = "\n".join(m.get_text_content() for m in result.messages)
        self.assertIn("First findings", text)
        self.assertIn("Latest edits", text)
        self.assertLess(self.counter.count_tokens(result.messages), 5000)
        self.assertEqual(result.messages[-2:], self.messages[-2:])

    def test_summary_reserves_the_configured_reasoning_response_budget(self):
        self.params.llm_config = LLMConfig(
            model="test", base_url="http://localhost/v1", api_key="test", max_tokens=8192
        )
        with patch("middleware.context_compaction.middleware.LLMCaller") as caller:
            caller.return_value.call_llm.return_value = SimpleNamespace(content="Summary")
            summarize = self.middleware._build_emergency_summarize_fn(self.params)
            self.assertEqual(summarize(self.messages[:2], "Summarize", 3072), "Summary")
        self.assertEqual(caller.return_value.call_llm.call_args.kwargs["max_tokens"], 8192)


if __name__ == "__main__":
    unittest.main()
