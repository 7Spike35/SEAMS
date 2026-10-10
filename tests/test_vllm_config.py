import unittest
from pathlib import Path

import evolve


class VllmConfigTests(unittest.TestCase):
    def base_config(self):
        return {
            "llm": {
                "api_key": "legacy-key",
                "base_url": "https://legacy.example/v1",
                "model": "legacy-model",
            },
            "evolve_agent": {"llm_config": {}},
        }

    def test_existing_llm_config_is_unchanged(self):
        config = self.base_config()
        self.assertEqual(
            evolve.get_llm_config(config, role="agent"),
            {
                "api_key": "legacy-key",
                "base_url": "https://legacy.example/v1",
                "model": "legacy-model",
            },
        )

    def test_shared_vllm_endpoint_is_used_by_both_roles(self):
        config = self.base_config()
        config["vllm"] = {
            "enabled": True,
            "host": "10.0.0.8",
            "port": "8000",
            "model": "Qwen/Qwen3-Coder",
        }

        actor = evolve.get_llm_config(config, role="agent")
        reflector = evolve.get_llm_config(config, role="evolve")

        self.assertEqual(actor["base_url"], "http://10.0.0.8:8000/v1")
        self.assertEqual(reflector["base_url"], actor["base_url"])
        self.assertEqual(actor["model"], "Qwen/Qwen3-Coder")
        self.assertEqual(actor["api_key"], "EMPTY")

    def test_actor_and_evolve_can_use_different_network_addresses(self):
        config = self.base_config()
        config["vllm"] = {
            "enabled": True,
            "model": "served-model",
            "api_key": "secret",
            "actor": {"host": "https://vllm.example.com", "port": 443},
            "evolve": {"host": "127.0.0.1", "port": 8000},
        }

        actor = evolve.get_llm_config(config, role="actor")
        reflector = evolve.get_llm_config(config, role="evolve")

        self.assertEqual(actor["base_url"], "https://vllm.example.com:443/v1")
        self.assertEqual(reflector["base_url"], "http://127.0.0.1:8000/v1")
        self.assertEqual(actor["model"], reflector["model"])
        self.assertEqual(actor["api_key"], "secret")

    def test_complete_base_url_is_supported(self):
        config = self.base_config()
        config["vllm"] = {
            "enabled": True,
            "model": "served-model",
            "actor": {"base_url": "https://actor.example/api/v1/"},
            "evolve": {"base_url": "http://localhost:9000/v1"},
        }

        self.assertEqual(
            evolve.get_llm_config(config, role="agent")["base_url"],
            "https://actor.example/api/v1",
        )

    def test_invalid_port_fails_fast(self):
        config = self.base_config()
        config["vllm"] = {
            "enabled": True,
            "host": "localhost",
            "port": "not-a-port",
        }

        with self.assertRaisesRegex(ValueError, "must be an integer"):
            evolve.get_llm_config(config, role="agent")

    def test_e2b_rejects_actor_loopback_but_allows_evolve_loopback(self):
        config = self.base_config()
        config["harbor"] = {"env": "e2b"}
        config["vllm"] = {
            "enabled": True,
            "model": "served-model",
            "actor": {"host": "localhost", "port": 8000},
            "evolve": {"host": "127.0.0.1", "port": 8000},
        }

        with self.assertRaisesRegex(ValueError, "runs inside E2B"):
            evolve.validate_vllm_runtime(config)

    def test_unresolved_vllm_environment_variable_fails_fast(self):
        config = self.base_config()
        config["vllm"] = {
            "enabled": True,
            "host": "${VLLM_ACTOR_HOST}",
            "port": 8000,
        }

        with self.assertRaisesRegex(ValueError, "Unresolved environment variable"):
            evolve.get_llm_config(config, role="agent")

    def test_build_llm_extra_patch_is_empty_by_default(self):
        self.assertEqual(evolve.build_llm_extra_patch(self.base_config()), {})

    def test_build_llm_extra_patch_disables_thinking_when_configured(self):
        config = self.base_config()
        config["vllm"] = {"enabled": True, "disable_thinking": True}
        self.assertEqual(
            evolve.build_llm_extra_patch(config),
            {
                "llm_config": {
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
                }
            },
        )


    def test_build_llm_extra_patch_applies_even_when_vllm_is_disabled(self):
        # The knob is declared under vllm but is a pure llm_config override; it
        # takes effect as long as the flag is explicitly set.
        config = self.base_config()
        config["vllm"] = {"enabled": False, "disable_thinking": True}
        self.assertEqual(
            evolve.build_llm_extra_patch(config),
            {
                "llm_config": {
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
                }
            },
        )

    def test_code_agent_patch_merges_thinking_override(self):
        config = self.base_config()
        config["code_agent_patch"] = {"llm_config": {"stream": True}}
        config["vllm"] = {"enabled": True, "disable_thinking": True}
        patch = evolve.deep_merge(
            config.get("code_agent_patch", {}), evolve.build_llm_extra_patch(config)
        )
        self.assertEqual(
            patch,
            {
                "llm_config": {
                    "stream": True,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                }
            },
        )

    def test_apply_serving_options_strips_stale_chat_template_kwargs(self):
        import tempfile
        from pathlib import Path

        tmp = Path(tempfile.mkdtemp())
        agent_yaml = tmp / "code_agent.yaml"
        agent_yaml.write_text(
            "llm_config:\n"
            "  model: ${env.LLM_MODEL}\n"
            "  stream: true\n"
            "  chat_template_kwargs:\n"
            "    enable_thinking: false\n"
            "  extra_body:\n"
            "    chat_template_kwargs:\n"
            "      enable_thinking: false\n",
            encoding="utf-8",
        )
        evolve.apply_serving_options_to_agent(tmp, "code_agent.yaml", self.base_config())
        import yaml

        written = yaml.safe_load(agent_yaml.read_text(encoding="utf-8"))
        self.assertNotIn("chat_template_kwargs", written["llm_config"])
        self.assertNotIn("extra_body", written["llm_config"])
        agent_yaml.unlink()
        tmp.rmdir()

    def test_apply_serving_options_sets_extra_body_when_disabling(self):
        import tempfile
        from pathlib import Path

        tmp = Path(tempfile.mkdtemp())
        agent_yaml = tmp / "code_agent.yaml"
        agent_yaml.write_text(
            "llm_config:\n  model: ${env.LLM_MODEL}\n", encoding="utf-8"
        )
        config = self.base_config()
        config["vllm"] = {"disable_thinking": True}
        evolve.apply_serving_options_to_agent(tmp, "code_agent.yaml", config)
        import yaml

        written = yaml.safe_load(agent_yaml.read_text(encoding="utf-8"))
        self.assertEqual(
            written["llm_config"]["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )
        agent_yaml.unlink()
        tmp.rmdir()






if __name__ == "__main__":
    unittest.main()
