#!/usr/bin/env python3
"""SEAMS evolution controller. Run with --config configs/seams.yaml."""

import argparse
import collections
import copy
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

from experiment_modes import (
    augment_evaluation_stats,
    data_source_label,
    evaluation_backend,
    evolution_boundary,
    rollout_k,
    run_configured_evaluation,
    run_restricted_evolution,
    validate_mode_config,
)
from benchmarks.task_manifest import (
    TaskBatchScheduler,
    TaskReservation,
    rollback_task_schedule,
)
from evolution_strategies import (
    AtomicLeaf,
    AtomicEvolutionRuntime,
    build_fixed_leaf_schema,
    build_probe_units,
    LeafMutability,
    PeriodicFullEvaluationPolicy,
    archive_change_manifest,
    assert_only_allowed_changes,
    build_full_evaluation_config,
    evaluation_for_trigger,
    load_periodic_evaluation_state,
    record_champion_checkpoint,
    record_periodic_evaluation,
    restore_workspace_snapshot,
    restore_dynamic_boundary_state,
    rollback_atomic_metadata,
    rollback_periodic_evaluation,
    parse_boundary_expansion,
    select_smoothed_checkpoint,
    snapshot_workspace,
    update_best_ever as update_best_ever_state,
    workspace_fingerprint,
)
from evolution_strategies.batch_trajectory import write_batch_trajectory_environment
from evolution_strategies.stability import validate_paired_stats
from evolution_strategies.free_selection import (
    RETIRED_CHANGE_REJECTION_PREFIX,
    free_selection_progress as _free_selection_progress,
    soft_frontier_leaf_ids as _soft_frontier_leaf_ids,
    summarize_free_selection as _free_selection_summary,
    validate_free_selection_artifact as _validate_free_selection_artifact,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = Path(__file__).resolve().parent
EVOLVE_AGENT_DIR = PROJECT_DIR / "agents" / "evolve_agent"
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"

load_dotenv(PROJECT_DIR / ".env", override=True)

# ---------------------------------------------------------------------------
# Config Loading: _base Inheritance + Deep Merge
# ---------------------------------------------------------------------------

def resolve_env_vars(obj):
    """Recursively resolve ${VAR_NAME} in config values with environment variables. Unmatched ones are kept as-is."""
    if isinstance(obj, str):
        return re.sub(r'\$\{([^}]+)\}', lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: resolve_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_env_vars(item) for item in obj]
    return obj


def deep_merge(base: dict, overlay: dict) -> dict:
    """Deep merge two dicts, overlay overrides base."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(config_path: str) -> dict:
    """Load config file with _base inheritance chain support."""
    config_path = Path(config_path).resolve()
    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "_base" not in raw:
        return resolve_env_vars(raw)

    base_ref = raw.pop("_base")
    base_path = (config_path.parent / base_ref).resolve()
    base = load_config(str(base_path))

    meta = {}
    for key in list(raw.keys()):
        if key.startswith("_"):
            meta[key] = raw.pop(key)

    config = deep_merge(base, raw)

    # Mutually-exclusive data-source keys: if the overlay explicitly sets one,
    # drop the other inherited from base so downstream readers see a single source.
    if 'path' in raw and 'dataset' in config and 'dataset' not in raw:
        config.pop('dataset', None)
    elif 'dataset' in raw and 'path' in config and 'path' not in raw:
        config.pop('path', None)

    config["_meta"] = meta
    return resolve_env_vars(config)


def resolve_source_dir(config: dict) -> Path:
    """Resolve source_config_dir, supporting absolute and relative paths (relative to PROJECT_DIR)."""
    raw = config["source_config_dir"]
    p = Path(raw)
    if p.is_absolute():
        return p
    return (PROJECT_DIR / raw).resolve()


def apply_agent_yaml_patch(yaml_path: Path, patch: dict, label: str = "patch") -> None:
    """Deep merge a patch dict into the specified agent yaml file."""
    if not patch:
        return
    if not yaml_path.exists():
        print(f"[{label}] Warning: {yaml_path} does not exist, skipping patch")
        return
    with open(yaml_path, encoding="utf-8") as f:
        agent_config = yaml.safe_load(f)
    patched = deep_merge(agent_config, patch)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(patched, f, default_flow_style=False, allow_unicode=True)
    print(f"[{label}] Applied patch to {yaml_path.name}: {list(patch.keys())}")


def apply_code_agent_patch(workspace_dir: Path, agent_config_filename: str, patch: dict) -> None:
    """Apply code_agent_patch to the agent config in workspace."""
    apply_agent_yaml_patch(workspace_dir / agent_config_filename, patch, label="code_agent_patch")


def build_llm_extra_patch(config: dict) -> dict:
    """Derive an agent llm_config patch from serving-layer options in the config.

    Currently translates ``vllm.disable_thinking`` into an ``extra_body``
    override so Qwen3-family models served by vLLM stop emitting native
    reasoning tokens before their tool call (which previously could exhaust the
    ``max_tokens`` budget and abort the episode with no tool call). The fields
    must ride on ``extra_body`` — the OpenAI SDK rejects unknown top-level
    kwargs such as ``chat_template_kwargs`` at ``chat.completions.create()``.
    Returns an empty dict when nothing needs to be patched.
    """
    vllm_cfg = config.get("vllm", {}) or {}
    patch: dict = {}
    if vllm_cfg.get("disable_thinking", False):
        patch["llm_config"] = {
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
        }
    return patch


def apply_serving_options_to_agent(
    workspace_dir: Path, agent_config_filename: str, config: dict
) -> None:
    """Idempotently sync serving-layer llm overrides into the workspace agent yaml.

    Handles ``vllm.disable_thinking`` (the ``extra_body`` encoding) and strips
    stale keys — e.g. the old top-level ``chat_template_kwargs`` written by
    earlier buggy versions, which the OpenAI SDK rejects as an unexpected
    ``chat.completions.create()`` kwarg. Safe to call on resume and no-op when
    the flag is not configured.
    """
    yaml_path = workspace_dir / agent_config_filename
    if not yaml_path.exists():
        return
    vllm_cfg = config.get("vllm", {}) or {}
    disable = bool(vllm_cfg.get("disable_thinking", False))

    with open(yaml_path, encoding="utf-8") as f:
        agent_config = yaml.safe_load(f) or {}
    llm_cfg = agent_config.setdefault("llm_config", {})
    if not isinstance(llm_cfg, dict):
        return
    changed = False

    if "chat_template_kwargs" in llm_cfg:
        llm_cfg.pop("chat_template_kwargs", None)
        changed = True

    extra_body = llm_cfg.get("extra_body")
    if isinstance(extra_body, dict):
        ctk = extra_body.get("chat_template_kwargs")
        if isinstance(ctk, dict) and "enable_thinking" in ctk:
            ctk.pop("enable_thinking", None)
            if not ctk:
                extra_body.pop("chat_template_kwargs", None)
            if not extra_body:
                llm_cfg.pop("extra_body", None)
            changed = True

    if disable:
        llm_cfg.setdefault("extra_body", {})["chat_template_kwargs"] = {
            "enable_thinking": False
        }
        changed = True

    if changed:
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(agent_config, f, default_flow_style=False, allow_unicode=True)
        print(
            f"[serving_options] Synced llm_config overrides in {yaml_path.name}: "
            f"disable_thinking={disable}"
        )




def build_evolve_agent_patch(evolve_agent_cfg: dict) -> dict:
    """Extract fields from evolve_agent config to patch into evolve_agent.yaml.
    Same format as code_agent_patch, passed through directly as target yaml structure."""
    return dict(evolve_agent_cfg)


def _build_vllm_base_url(vllm_config: dict, role: str) -> str:
    """Build an OpenAI-compatible vLLM URL for an agent role.

    Common values live directly under ``vllm``. ``vllm.actor`` and
    ``vllm.evolve`` may override them when the code agent (usually inside E2B)
    and the local evolve agent need different network addresses.
    """
    role_key = "actor" if role in {"agent", "actor"} else "evolve"
    common = {
        key: value
        for key, value in vllm_config.items()
        if key not in {"enabled", "actor", "evolve"}
    }
    role_config = vllm_config.get(role_key, {}) or {}
    if not isinstance(role_config, dict):
        raise ValueError(f"vllm.{role_key} must be a mapping")
    endpoint = deep_merge(common, role_config)

    # Advanced users may provide the complete OpenAI-compatible endpoint.
    explicit_base_url = str(endpoint.get("base_url", "")).strip()
    if explicit_base_url:
        if re.search(r"\$\{[^}]+\}", explicit_base_url):
            raise ValueError(f"Unresolved environment variable in vllm.{role_key}.base_url")
        return explicit_base_url.rstrip("/")

    host = str(endpoint.get("host", "")).strip().rstrip("/")
    if re.search(r"\$\{[^}]+\}", host):
        raise ValueError(f"Unresolved environment variable in vllm.{role_key}.host")
    if not host:
        raise ValueError(
            f"vllm is enabled but vllm.{role_key}.host (or vllm.host) is empty"
        )

    scheme = str(endpoint.get("scheme", "http")).strip() or "http"
    if "://" not in host:
        host = f"{scheme}://{host}"

    parsed = urllib.parse.urlsplit(host)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid vLLM host for {role_key}: {host!r}")

    port_value = endpoint.get("port")
    netloc = parsed.netloc
    if port_value not in (None, ""):
        try:
            port = int(port_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"vllm.{role_key}.port (or vllm.port) must be an integer"
            ) from exc
        if not 1 <= port <= 65535:
            raise ValueError(f"Invalid vLLM port for {role_key}: {port}")
        # A port embedded in host takes precedence, which also handles IPv6.
        if parsed.port is None:
            hostname = parsed.hostname or ""
            if ":" in hostname and not hostname.startswith("["):
                hostname = f"[{hostname}]"
            userinfo = ""
            if parsed.username:
                userinfo = parsed.username
                if parsed.password:
                    userinfo += f":{parsed.password}"
                userinfo += "@"
            netloc = f"{userinfo}{hostname}:{port}"

    configured_path = str(endpoint.get("path", "/v1")).strip()
    path = parsed.path.rstrip("/")
    if not path:
        path = "/" + configured_path.strip("/") if configured_path.strip("/") else ""

    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, path, parsed.query, parsed.fragment)
    ).rstrip("/")


def get_llm_config(config: dict, role: str = "agent") -> dict:
    """Get the effective LLM connection for the specified role.

    Existing ``llm.base_url`` configuration remains supported. When
    ``vllm.enabled`` is true, the base URL is assembled from the vLLM host and
    port instead. The evolve role may still override model/API key through
    ``evolve_agent.llm_config``.
    """
    base_llm = config["llm"]
    vllm_config = config.get("vllm", {}) or {}
    if not vllm_config.get("enabled", False):
        # Keep the original AHE provider-resolution path unchanged.
        if role == "evolve":
            evolve_llm = config.get("evolve_agent", {}).get("llm_config", {})
            return {
                "api_key": evolve_llm.get("api_key", base_llm["api_key"]),
                "base_url": evolve_llm.get("base_url", base_llm["base_url"]),
                "model": evolve_llm.get("model", base_llm["model"]),
            }
        return {
            "api_key": base_llm["api_key"],
            "base_url": base_llm["base_url"],
            "model": base_llm["model"],
        }

    role_key = "actor" if role in {"agent", "actor"} else "evolve"
    role_llm = base_llm
    if role == "evolve":
        role_llm = deep_merge(
            base_llm, config.get("evolve_agent", {}).get("llm_config", {})
        )
    common_vllm = {
        key: value
        for key, value in vllm_config.items()
        if key not in {"enabled", "actor", "evolve"}
    }
    effective_vllm = deep_merge(
        common_vllm, vllm_config.get(role_key, {}) or {}
    )
    model = effective_vllm.get("model") or role_llm.get("model")
    if not model:
        raise ValueError(f"No model configured for vLLM {role_key}")
    if re.search(r"\$\{[^}]+\}", str(model)):
        raise ValueError(f"Unresolved environment variable in vllm.{role_key}.model")
    api_key = effective_vllm.get("api_key") or "EMPTY"
    if re.search(r"\$\{[^}]+\}", str(api_key)):
        raise ValueError(f"Unresolved environment variable in vllm.{role_key}.api_key")
    return {
        # vLLM accepts an arbitrary key unless --api-key is configured.
        "api_key": api_key,
        "base_url": _build_vllm_base_url(vllm_config, role),
        "model": model,
    }


def validate_vllm_runtime(config: dict) -> None:
    """Fail before launching E2B when its vLLM URL is host-local."""
    if not (config.get("vllm", {}) or {}).get("enabled", False):
        return

    actor_url = get_llm_config(config, role="agent")["base_url"]
    evolve_url = get_llm_config(config, role="evolve")["base_url"]
    if evaluation_backend(config) == "harbor" and config.get("harbor", {}).get("env") == "e2b":
        hostname = urllib.parse.urlsplit(actor_url).hostname or ""
        is_loopback = hostname.lower() == "localhost"
        try:
            is_loopback = is_loopback or ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            pass
        if is_loopback:
            raise ValueError(
                "Coding Agent runs inside E2B, so its vLLM endpoint cannot use "
                f"a loopback host ({actor_url}). Configure vllm.actor.host with "
                "an address reachable from the E2B sandbox. vllm.evolve.host may "
                "still use localhost because Evolve Agent runs on this machine."
            )

    print(f"[vllm] Coding Agent endpoint: {actor_url}")
    print(f"[vllm] Evolve Agent endpoint: {evolve_url}")


def set_llm_env(llm_cfg: dict) -> None:
    """Write LLM config to environment variables for ${env.LLM_*} references."""
    for cfg_key, env_key in [("api_key", "LLM_API_KEY"), ("base_url", "LLM_BASE_URL"), ("model", "LLM_MODEL")]:
        val = llm_cfg.get(cfg_key, "")
        if val:
            os.environ[env_key] = val


# ---------------------------------------------------------------------------
# Phase 0: Create Experiment Directory + Initialize Workspace
# ---------------------------------------------------------------------------

def sync_missing_agent_tools(source_config: Path, destination_config: Path) -> None:
    """Add newly shipped tools to an existing experiment agent config."""
    if not source_config.exists() or not destination_config.exists():
        return
    source = yaml.safe_load(source_config.read_text(encoding="utf-8")) or {}
    destination = yaml.safe_load(destination_config.read_text(encoding="utf-8")) or {}
    source_tools = source.get("tools", []) or []
    destination_tools = destination.setdefault("tools", [])
    existing_names = {
        str(tool.get("name"))
        for tool in destination_tools
        if isinstance(tool, dict) and tool.get("name")
    }
    missing = [
        tool
        for tool in source_tools
        if isinstance(tool, dict) and str(tool.get("name")) not in existing_names
    ]
    if not missing:
        return
    destination_tools[0:0] = missing
    destination_config.write_text(
        yaml.safe_dump(destination, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        f"[exp] Added {len(missing)} new tools to {destination_config.name}: "
        + ", ".join(str(tool.get("name")) for tool in missing)
    )


def sync_dynamic_boundary_agent_contract(source_root: Path, destination_root: Path) -> None:
    """Upgrade controller-owned Evolve files in resumable experiments.

    Experiment-local Harness content remains untouched. These files implement
    the boundary protocol itself, so mixing an old single-leaf tool schema with
    a new fixed-schema controller would be unsafe and fail unpredictably.
    """
    managed_files = (
        "evolve_agent.yaml",
        "evolve_boundary_agent.yaml",
        "evolve_prompt.md",
        "tool_descriptions/edit_atomic_leaf.tool.yaml",
        "tool_descriptions/inspect_atomic_leaf.tool.yaml",
        "tool_descriptions/submit_boundary_expansion.tool.yaml",
        "tools/__init__.py",
        "tools/trajectory_tools.py",
        "tools/file_tools/atomic_leaf.py",
        "tools/session_tools/__init__.py",
        "tools/session_tools/submit_boundary_expansion.py",
    )
    for relative in managed_files:
        source = source_root / relative
        destination = destination_root / relative
        if not source.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

def create_experiment_dir(config: dict, config_path: str, experiment_name: str | None = None) -> Path:
    """Create a new experiment directory, save config snapshot and evolve agent config, return experiment dir path."""
    if experiment_name:
        exp_dir = EXPERIMENTS_DIR / experiment_name
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
        meta_name = config.get("_meta", {}).get("_name", "")
        dir_name = f"{timestamp}__{meta_name}" if meta_name else timestamp
        exp_dir = EXPERIMENTS_DIR / dir_name

    exp_dir.mkdir(parents=True, exist_ok=True)

    # Save the merged complete config snapshot (not raw file copy)
    snapshot_path = exp_dir / "config_snapshot.yaml"
    if not snapshot_path.exists():
        snapshot = {k: v for k, v in config.items() if k != "_meta"}
        if config.get("_free_initial_boundary_worker"):
            # The full machine-readable worker config is retained by the
            # parent under selection/configs. The agent receives the concise
            # eligible inventory and soft frontier through iteration inputs,
            # not private retirement bookkeeping in the config snapshot.
            snapshot.pop("_free_initial_boundary_worker", None)
            snapshot.pop("evolution_control", None)
            snapshot["isolated_pre_iteration"] = True
        with open(snapshot_path, "w", encoding="utf-8") as f:
            yaml.dump(snapshot, f, default_flow_style=False, allow_unicode=True)
        print("[exp] Config snapshot saved")

    # If overlay config, also save the original overlay file
    if config.get("_meta") and not config.get("_free_initial_boundary_worker"):
        overlay_dst = exp_dir / "experiment_overlay.yaml"
        if not overlay_dst.exists() and Path(config_path).exists():
            shutil.copy2(config_path, overlay_dst)

    # Copy evolve agent directory into exp_dir/evolve_agent/
    evolve_dst = exp_dir / "evolve_agent"
    if EVOLVE_AGENT_DIR.is_dir():
        if not evolve_dst.exists():
            shutil.copytree(EVOLVE_AGENT_DIR, evolve_dst)
        else:
            for item in EVOLVE_AGENT_DIR.iterdir():
                dst = evolve_dst / item.name
                if dst.exists():
                    continue
                if item.is_file():
                    shutil.copy2(item, dst)
                elif item.is_dir():
                    shutil.copytree(item, dst)
        # Existing experiments keep their patched agent files, but receive new
        # read-only tools and schemas introduced after the run was created.
        for source in EVOLVE_AGENT_DIR.rglob("*"):
            relative = source.relative_to(EVOLVE_AGENT_DIR)
            destination = evolve_dst / relative
            if source.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            elif not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        for config_name in (
            "evolve_agent.yaml",
            "evolve_boundary_agent.yaml",
        ):
            sync_missing_agent_tools(
                EVOLVE_AGENT_DIR / config_name,
                evolve_dst / config_name,
            )
        dynamic_boundary_config = (
            (config.get("evolution_control", {}) or {}).get(
                "dynamic_boundary", {}
            )
            or {}
        )
        if dynamic_boundary_config.get("enabled", False):
            sync_dynamic_boundary_agent_contract(EVOLVE_AGENT_DIR, evolve_dst)

    (exp_dir / "runs").mkdir(exist_ok=True)

    print(f"[exp] Experiment directory: {exp_dir}")
    return exp_dir


def init_workspace(source_dir: Path, workspace_dir: Path) -> bool:
    """Copy from source config directory to workspace and git init. Returns whether a new initialization was performed."""
    if workspace_dir.exists() and (workspace_dir / ".git").exists():
        print("[init] Workspace already exists with git history, skipping initialization")
        return False

    print(f"[init] Initializing workspace from {source_dir} to {workspace_dir}")
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)

    shutil.copytree(source_dir, workspace_dir)

    subprocess.run(["git", "init"], cwd=workspace_dir, check=True, capture_output=True)
    # Experiment workspaces are internal repositories and must not depend on
    # the login user's global Git configuration (root commonly has none).
    subprocess.run(
        ["git", "config", "user.name", "SEAMS"],
        cwd=workspace_dir, check=True, capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "seams@localhost"],
        cwd=workspace_dir, check=True, capture_output=True,
    )
    exclude_path = workspace_dir / ".git" / "info" / "exclude"
    existing_excludes = exclude_path.read_text(encoding="utf-8")
    runtime_excludes = "\n# CHE runtime artifacts\n__pycache__/\n*.py[cod]\n"
    if "# CHE runtime artifacts" not in existing_excludes:
        exclude_path.write_text(
            existing_excludes.rstrip() + runtime_excludes,
            encoding="utf-8",
        )
    subprocess.run(["git", "add", "-A"], cwd=workspace_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "v0: baseline from " + source_dir.name],
        cwd=workspace_dir, check=True, capture_output=True,
    )
    print("[init] Workspace initialization complete, baseline committed")
    return True


def commit_runtime_agent_config(
    workspace_dir: Path, agent_config_filename: str
) -> None:
    """Make provider/runtime patching part of v0, not an evolution proposal."""
    subprocess.run(
        ["git", "add", "--", agent_config_filename],
        cwd=workspace_dir,
        check=True,
        capture_output=True,
    )
    staged = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", agent_config_filename],
        cwd=workspace_dir,
        capture_output=True,
    )
    if staged.returncode == 0:
        return
    if staged.returncode != 1:
        raise subprocess.CalledProcessError(
            staged.returncode, staged.args, output=staged.stdout, stderr=staged.stderr
        )
    subprocess.run(
        ["git", "commit", "-m", "v0: apply runtime agent configuration"],
        cwd=workspace_dir,
        check=True,
        capture_output=True,
    )
    print("[init] Runtime agent configuration committed as baseline")


# ---------------------------------------------------------------------------
# Phase 1: Run Evaluation
# ---------------------------------------------------------------------------

def find_latest_job_dir(jobs_root: Path) -> Path | None:
    """Find the latest job directory."""
    if not jobs_root.exists():
        return None
    job_dirs = [
        d for d in jobs_root.iterdir()
        if d.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}__\d{2}-\d{2}-\d{2}", d.name)
    ]
    if not job_dirs:
        return None
    return max(job_dirs, key=lambda d: d.name)


class HarborJobTimeoutError(Exception):
    """Single harbor evaluation timeout."""
    pass


class ExperimentTimeoutError(Exception):
    """Total experiment duration timeout."""
    pass


def wait_for_job(jobs_root: Path, started_after: str | None,
                 poll_interval: int = 30, timeout_minutes: int = 0) -> Path:
    """Poll and wait for harbor job to complete, return job_dir. timeout_minutes <= 0 means no limit."""
    timeout_sec = timeout_minutes * 60 if timeout_minutes > 0 else 0
    t0 = time.monotonic()

    timeout_msg = f", timeout {timeout_minutes} min" if timeout_sec else ""
    print(f"[eval] Waiting for evaluation to complete, checking every {poll_interval}s{timeout_msg}...")

    while True:
        if timeout_sec and (time.monotonic() - t0) > timeout_sec:
            elapsed_min = (time.monotonic() - t0) / 60
            raise HarborJobTimeoutError(
                f"Harbor evaluation timeout: waited {elapsed_min:.1f} min, exceeded limit of {timeout_minutes} min"
            )

        job_dir = find_latest_job_dir(jobs_root)
        if job_dir is None:
            time.sleep(poll_interval)
            continue

        if started_after and job_dir.name <= started_after:
            time.sleep(poll_interval)
            continue

        result_path = job_dir / "result.json"
        if not result_path.exists():
            time.sleep(poll_interval)
            continue

        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("finished_at") is not None:
                print(f"[eval] Evaluation complete: {job_dir.name}")
                return job_dir
        except (json.JSONDecodeError, KeyError):
            pass

        time.sleep(poll_interval)


def _build_harbor_cmd(config: dict, workspace_dir: Path, agent_config_filename: str,
                      iteration_dir: Path, n_concurrent_override: int | None = None) -> list[str]:
    """Build the harbor CLI command list."""
    harbor_cfg = config["harbor"]
    dataset = config.get("dataset")
    task_path = config.get("path")
    llm_cfg = get_llm_config(config, role="agent")
    model = llm_cfg["model"]

    config_path = (workspace_dir / agent_config_filename).resolve()
    k = int(harbor_cfg.get("k", 1))
    n_concurrent = n_concurrent_override or harbor_cfg["n_concurrent"]

    timeout_multiplier = float(harbor_cfg.get("timeout_multiplier", 1.0))
    if timeout_multiplier <= 0:
        raise ValueError("harbor.timeout_multiplier must be greater than zero")
    agent_timeout_seconds = harbor_cfg.get("agent_timeout_seconds")
    verifier_timeout_seconds = harbor_cfg.get("verifier_timeout_seconds")
    job_config: dict = {}
    if agent_timeout_seconds is not None:
        agent_timeout_seconds = float(agent_timeout_seconds)
        if agent_timeout_seconds <= 0:
            raise ValueError(
                "harbor.agent_timeout_seconds must be greater than zero"
            )
        # Passing --agent makes Harbor replace the AgentConfig loaded from
        # --config. Put the complete agent definition in the JobConfig and do
        # not pass the overriding CLI options when an independent cap is set.
        job_config["agents"] = [
            {
                "name": harbor_cfg["agent"],
                "model_name": model,
                "max_timeout_sec": agent_timeout_seconds / timeout_multiplier,
                "kwargs": {"config_path": str(config_path)},
            }
        ]
    if verifier_timeout_seconds is not None:
        verifier_timeout_seconds = float(verifier_timeout_seconds)
        if verifier_timeout_seconds <= 0:
            raise ValueError(
                "harbor.verifier_timeout_seconds must be greater than zero"
            )
        # Harbor multiplies task and max timeouts by timeout_multiplier. Store
        # the pre-multiplier cap so this setting describes the effective wall
        # clock limit and does not shorten the Coding Agent timeout.
        job_config["verifier"] = {
            "max_timeout_sec": verifier_timeout_seconds / timeout_multiplier
        }

    cmd = ["harbor", "run"]
    if agent_timeout_seconds is None:
        cmd.extend(
            [
                "--agent", harbor_cfg["agent"],
                "--model", model,
                "--ak", f"config_path={config_path}",
            ]
        )
    cmd.extend(
        [
            "--env", harbor_cfg["env"],
            "--n-concurrent", str(n_concurrent),
            "--jobs-dir", str(iteration_dir),
        ]
    )

    if job_config:
        job_config_path = iteration_dir / ".harbor-job-config.yaml"
        job_config_path.parent.mkdir(parents=True, exist_ok=True)
        job_config_path.write_text(
            yaml.safe_dump(job_config, sort_keys=True),
            encoding="utf-8",
        )
        cmd.extend(["--config", str(job_config_path)])
    if timeout_multiplier != 1.0:
        cmd.extend(["--timeout-multiplier", str(timeout_multiplier)])

    if k > 1:
        cmd.extend(["-k", str(k)])

    if task_path:
        resolved = Path(task_path)
        if not resolved.is_absolute():
            resolved = (PROJECT_DIR / resolved).resolve()
        cmd.extend(["-p", str(resolved)])
    elif dataset:
        cmd.extend(["--dataset", dataset])
    else:
        raise ValueError("Config must specify either 'dataset' or 'path'")

    for tn in config.get("task_names", []):
        cmd.extend(["-t", tn])
    for xn in config.get("exclude_task_names", []):
        cmd.extend(["-x", xn])

    if harbor_cfg.get("force_build"):
        cmd.append("--force-build")

    return cmd


def launch_harbor(config: dict, workspace_dir: Path, agent_config_filename: str,
                  iteration_dir: Path, label: str = "",
                  n_concurrent_override: int | None = None) -> tuple[subprocess.Popen, str]:
    """Launch harbor evaluation process without waiting. Returns (proc, started_after).

    Use wait_for_harbor() to wait for completion and get the job_dir.
    Thread-safe: uses env= to pass LLM vars to the subprocess without
    modifying the process-global environment.
    """
    llm_cfg = get_llm_config(config, role="agent")

    sub_env = os.environ.copy()
    for cfg_key, env_key in [("api_key", "LLM_API_KEY"),
                             ("base_url", "LLM_BASE_URL"),
                             ("model", "LLM_MODEL")]:
        val = llm_cfg.get(cfg_key, "")
        if val:
            sub_env[env_key] = val

    e2b_sandbox_timeout = config["harbor"].get("e2b_sandbox_timeout")
    if e2b_sandbox_timeout is not None:
        sub_env["E2B_SANDBOX_TIMEOUT"] = str(int(e2b_sandbox_timeout))

    prev_latest = find_latest_job_dir(iteration_dir)
    started_after = prev_latest.name if prev_latest else ""

    cmd = _build_harbor_cmd(config, workspace_dir, agent_config_filename,
                            iteration_dir, n_concurrent_override=n_concurrent_override)

    tag = f" [{label}]" if label else ""
    print(f"[eval{tag}] Starting evaluation: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT_DIR,
        stdout=sys.stdout,
        stderr=sys.stderr,
        env=sub_env,
    )
    return proc, started_after


def wait_for_harbor(proc: subprocess.Popen, iteration_dir: Path,
                    started_after: str, timeout_minutes: int = 0,
                    label: str = "") -> Path:
    """Wait for a previously launched harbor process to finish and return its job_dir."""
    tag = f" [{label}]" if label else ""
    try:
        job_dir = wait_for_job(iteration_dir, started_after or None, timeout_minutes=timeout_minutes)
    except HarborJobTimeoutError:
        print(f"[eval{tag}] Harbor evaluation timeout ({timeout_minutes} min), terminating...")
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        job_dir = find_latest_job_dir(iteration_dir)
        if job_dir is None:
            raise HarborJobTimeoutError(f"Harbor evaluation timeout with no completed job directory{tag}")
        print(f"[eval{tag}] Using existing results after timeout: {job_dir.name}")
        return job_dir

    if proc.poll() is None:
        print(f"[eval{tag}] Harbor process still running, waiting for exit...")
        proc.wait()

    return job_dir


def run_harbor(config: dict, workspace_dir: Path, agent_config_filename: str,
               iteration_dir: Path) -> Path:
    """Start harbor evaluation and wait for completion. Results are written directly to iteration_dir."""
    job_timeout = int(config.get("harbor_job_timeout_minutes") or 0)
    proc, started_after = launch_harbor(config, workspace_dir, agent_config_filename, iteration_dir)
    return wait_for_harbor(proc, iteration_dir, started_after, timeout_minutes=job_timeout)


# ---------------------------------------------------------------------------
# Phase 2: Compute Evaluation Results
# ---------------------------------------------------------------------------

_EXCEPTION_LINE_RE = re.compile(
    r"^([a-zA-Z_][\w.]*(?:Error|Exception|Timeout|Fault))\b"
)


def _extract_exception_type(exc_text: str) -> str:
    """Extract Python exception class name from exception.txt content.

    Strategy:
    1. Prefer regex matching standard exception names (ending with Error/Exception/Timeout/Fault)
    2. Fallback to "module.ClassName: message" format, requiring class name >= 4 chars (to exclude apt 'E:' etc.)
    Both passes scan from the last line upward.
    """
    lines = exc_text.strip().splitlines()
    # First pass: exact match for standard exception naming
    for line in reversed(lines):
        stripped = line.strip()
        m = _EXCEPTION_LINE_RE.match(stripped)
        if m:
            full_name = m.group(1)
            return full_name.rsplit(".", 1)[-1]
    # Second pass: loose match for "ClassName: message" format
    for line in reversed(lines):
        stripped = line.strip()
        if ":" in stripped and not stripped.startswith(" "):
            candidate = stripped.split(":")[0].strip()
            parts = candidate.rsplit(".", 1)
            short = parts[-1] if len(parts) > 1 else parts[0]
            if short and len(short) >= 4 and short[0].isupper() and short.isidentifier():
                return short
    return "Unknown"


def _harness_load_failure_reason(exc_text: str) -> str | None:
    """Classify deterministic agent/Harness bootstrap failures.

    Timeouts and verifier failures are deliberately excluded: only errors that
    prove the candidate cannot be imported, parsed, or loaded qualify for a
    hard rollback and boundary contraction.
    """
    exc_type = _extract_exception_type(exc_text)
    lowered = exc_text.lower()
    if "timeout" in lowered or "verifier" in lowered:
        return None
    direct_markers = {
        "ModuleNotFoundError": ("no module named",),
        "ImportError": (
            "cannot import name",
            "failed to import",
            "attempted relative import",
        ),
        "SyntaxError": ("syntaxerror",),
        "IndentationError": ("indentationerror",),
        "TabError": ("taberror",),
    }
    for marker in direct_markers.get(exc_type, ()):
        if marker in lowered:
            return f"{exc_type}: {marker}"
    load_context = (
        "middleware",
        "agent config",
        "agent_loader",
        "load_agent",
        "tool config",
        "yaml",
    )
    load_markers = (
        "failed to load",
        "failed to import",
        "cannot import",
        "has no attribute",
        "could not load",
        "failed to instantiate",
        "validationerror",
        "parse error",
    )
    if any(context in lowered for context in load_context):
        for marker in load_markers:
            if marker in lowered:
                return f"{exc_type}: {marker}"
    return None


def pass_at_k_est(n: int, c: int, k: int) -> float:
    """Chen et al. unbiased estimator for single-task pass@k.
    n = total samples, c = number of correct samples."""
    if k > n or k < 0 or n == 0:
        return float("nan")
    num_wrong = n - c
    if num_wrong >= k:
        return 1.0 - math.comb(num_wrong, k) / math.comb(n, k)
    return 1.0 if c > 0 else 0.0


def compute_pass_at_k_metrics(per_task_rollouts: dict, k: int) -> dict:
    """Compute pass@1, pass@2, ..., pass@k aggregate metrics using Chen et al. estimator.

    Returns dict:
      pass_at: {1: rate, 2: rate, ..., k: rate}  - macro-averaged over eligible tasks (n>=i)
      per_task_pass_at: {task_name: {1: est, 2: est, ...}}  - per-task estimates
      eligible_counts: {1: n_tasks, 2: n_tasks, ...}  - tasks with n>=i for each i
    """
    pass_at: dict[int, float] = {}
    per_task_pass_at: dict[str, dict[int, float]] = {}
    eligible_counts: dict[int, int] = {}

    for i in range(1, k + 1):
        estimates = []
        for task_name, ro in sorted(per_task_rollouts.items()):
            n = ro["n_pass"] + ro["n_fail"] + ro.get("n_exception", 0)
            c = ro["n_pass"]
            if n >= i:
                est = pass_at_k_est(n, c, i)
                estimates.append(est)
                per_task_pass_at.setdefault(task_name, {})[i] = est
        eligible_counts[i] = len(estimates)
        pass_at[i] = sum(estimates) / len(estimates) if estimates else 0.0

    return {
        "pass_at": pass_at,
        "per_task_pass_at": per_task_pass_at,
        "eligible_counts": eligible_counts,
    }


def _verifier_completed_test_cases(trial_dir: Path) -> bool:
    """Recognize pytest execution, keeping setup/unknown timeouts unclassified.

    Collection alone is insufficient: an import or fixture can still be waiting
    on infrastructure. Require an actual pass/fail progress entry in the
    verifier's own output before treating its time budget as a task outcome.
    """
    stdout = trial_dir / "verifier" / "test-stdout.txt"
    if not stdout.is_file():
        return False
    text = stdout.read_text(errors="replace")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    collection = re.search(
        r"(?m)^(?:collecting \.\.\.[ \t]+)?collected [1-9]\d* items?\b", text
    )
    if collection is None:
        return False
    return bool(re.search(
        r"(?m)^\S+\.py(?:::\S+)?[ \t]+"
        r"(?:[.FsxX]*[.F][.FsxX]*(?:[ \t]|$)|(?:PASSED|FAILED)\b)",
        text[collection.end():],
    ))


def _agent_terminated_with_api_error(trial_dir: Path) -> bool:
    """Catch swallowed NexAU API failures without rejecting recovered retries.

    Some nexau-harbor versions exit zero after printing an unhandled traceback,
    so Harbor still runs the verifier and writes an ordinary reward. Require a
    terminal API exception (or its matching NexAU wrapper), not an error keyword
    anywhere in the trajectory. Raw rewards remain untouched; the batch validity
    gate excludes the contaminated measurement.
    """
    log = trial_dir / "agent" / "nexau.txt"
    if not log.is_file():
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 262144))
        text = stream.read().decode("utf-8", errors="replace").strip()
    if "Traceback (most recent call last):" not in text:
        return False
    api_errors = re.findall(
        r"(?m)^(?:openai\.)?(?:APIConnectionError|APITimeoutError|"
        r"RateLimitError|AuthenticationError|PermissionDeniedError|"
        r"InternalServerError): ([^\n]+)$",
        text,
    )
    if not api_errors:
        return False
    final_line = text.splitlines()[-1]
    return bool(re.fullmatch(
        r"(?:openai\.)?(?:APIConnectionError|APITimeoutError|"
        r"RateLimitError|AuthenticationError|PermissionDeniedError|"
        r"InternalServerError): .+", final_line
    )) or final_line == f"RuntimeError: Error in agent execution: {api_errors[-1]}"


def compute_stats(job_dir: Path, k: int = 1) -> dict:
    """Compute detailed evaluation statistics from harbor raw job_dir.

    When k>1, groups trials by task name: a task passes only if ALL k rollouts pass.

    Returns dict:
      pass_rate:       Pass rate over all tasks; when k>1, this is pass@1 (Chen et al.)
      n_pass:          Number of tasks that pass (all rollouts pass when k>1)
      n_fail:          Number of tasks that fail
      n_exception:     Number of tasks with all-exception results
      n_total:         Number of unique tasks
      k:               Rollout count per task
      exception_types: dict[str, int] - Exception type distribution
      task_results:    dict[task_name, "pass"|"fail"|"exception"] - Per-task results
      per_task_rollouts: dict[task_name, {n_pass, n_fail, n_exception, total}] - Per-task rollout detail (when k>1)
      trial_stats:     dict with raw per-trial counts (when k>1)
    """
    trial_dirs = [
        d for d in job_dir.iterdir()
        if d.is_dir() and (d / "result.json").exists()
    ]

    # Collect per-trial results grouped by task name
    task_trials: dict[str, list[str]] = {}
    exception_types: dict[str, int] = {}
    timeout_trial_counts: dict[str, int] = {}
    harness_load_failure_reasons: list[str] = []
    infrastructure_error_tasks: set[str] = set()
    verifier_execution_timeout_tasks: set[str] = set()
    invalid_result_tasks: set[str] = set()

    for trial_dir in sorted(trial_dirs):
        trial_metadata = json.loads((trial_dir / "result.json").read_text())
        task_name = trial_metadata.get("task_name") or re.sub(r"__[A-Za-z0-9]{6,}$", "", trial_dir.name)
        if "finished_at" in trial_metadata and not trial_metadata["finished_at"]:
            invalid_result_tasks.add(task_name)
        reward_src = trial_dir / "verifier" / "reward.txt"
        exception_src = trial_dir / "exception.txt"
        if _agent_terminated_with_api_error(trial_dir):
            infrastructure_error_tasks.add(task_name)

        # Harbor may materialize a zero reward alongside exception.txt for an
        # agent/verifier/runtime error.  The exception is the authoritative
        # execution outcome; checking reward first silently converted those
        # errors into ordinary task failures and hid them from diagnostics and
        # stability accounting.
        if exception_src.exists():
            result = "exception"
            exc_text = exception_src.read_text(errors="replace").strip()
            exc_type = _extract_exception_type(exc_text)
            exception_types[exc_type] = exception_types.get(exc_type, 0) + 1
            if exc_type in {
                "APIConnectionError", "APITimeoutError", "RateLimitError",
                "AuthenticationError", "PermissionDeniedError",
                "EnvironmentStartTimeoutError", "EnvironmentBuildError",
                "HarborJobTimeoutError",
            }:
                infrastructure_error_tasks.add(task_name)
            elif exc_type == "VerifierTimeoutError":
                # A finished trial that exhausted its verifier budget is a
                # zero-score timeout, including dependency/setup timeouts.
                # Test progress is diagnostic only; it must not stop the batch.
                if _verifier_completed_test_cases(trial_dir):
                    verifier_execution_timeout_tasks.add(task_name)
            load_failure_reason = _harness_load_failure_reason(exc_text)
            if load_failure_reason is not None:
                harness_load_failure_reasons.append(load_failure_reason)
            if "Timeout" in exc_type:
                timeout_trial_counts[task_name] = (
                    timeout_trial_counts.get(task_name, 0) + 1
                )
        elif reward_src.exists():
            try:
                reward_val = float(reward_src.read_text().strip())
                if not math.isfinite(reward_val):
                    invalid_result_tasks.add(task_name)
                result = "pass" if reward_val >= 1.0 else "fail"
            except ValueError:
                invalid_result_tasks.add(task_name)
                result = "fail"
        else:
            invalid_result_tasks.add(task_name)
            result = "exception"
            exception_types["Unknown"] = exception_types.get("Unknown", 0) + 1

        task_trials.setdefault(task_name, []).append(result)

    # Aggregate per-task results (all rollouts must pass when k>1)
    task_results: dict[str, str] = {}
    per_task_rollouts: dict[str, dict] = {}
    trial_n_pass = 0
    trial_n_fail = 0
    trial_n_exception = 0

    for task_name, trials in sorted(task_trials.items()):
        tp = trials.count("pass")
        tf = trials.count("fail")
        te = trials.count("exception")
        trial_n_pass += tp
        trial_n_fail += tf
        trial_n_exception += te

        if tp == len(trials):
            task_results[task_name] = "pass"
        elif te == len(trials):
            task_results[task_name] = "exception"
        else:
            task_results[task_name] = "fail"

        if k > 1:
            per_task_rollouts[task_name] = {
                "n_pass": tp,
                "n_fail": tf,
                "n_exception": te,
                "total": len(trials),
            }

    n_pass = sum(1 for r in task_results.values() if r == "pass")
    n_fail = sum(1 for r in task_results.values() if r == "fail")
    n_exception = sum(1 for r in task_results.values() if r == "exception")
    n_total = len(task_results)

    pass_rate = n_pass / n_total if n_total > 0 else 0.0

    n_trials_total = trial_n_pass + trial_n_fail + trial_n_exception

    # Compute pass@k metrics (Chen et al. estimator)
    pass_at_k_metrics: dict | None = None
    if k > 1:
        pass_at_k_metrics = compute_pass_at_k_metrics(per_task_rollouts, k)

        # Use pass@1 as primary metric
        pass_rate = pass_at_k_metrics['pass_at'].get(1, 0.0)

        trial_pass_rate = trial_n_pass / n_trials_total if n_trials_total > 0 else 0.0
        pass_at_parts = " | ".join(f"pass@{i}={pass_at_k_metrics['pass_at'][i]:.1%}" for i in range(1, k + 1))
        print(f"[stats] {n_trials_total} trials across {n_total} tasks (k={k})")
        print(f"[stats] Per-trial: {trial_n_pass} pass, {trial_n_fail} fail, {trial_n_exception} exception (trial pass rate: {trial_pass_rate:.1%})")
        print(f"[stats] {pass_at_parts}")
    else:
        print(f"[stats] {n_total} tasks: {n_pass} pass, {n_fail} fail, {n_exception} exception")
        print(f"[stats] Pass rate: {pass_rate:.1%}")

    if exception_types:
        print(f"[stats] Exception types: {exception_types}")

    timeout_tasks = sorted(timeout_trial_counts)
    if timeout_tasks:
        print(f"[stats] Timeout tasks ({len(timeout_tasks)}): {', '.join(sorted(timeout_tasks))}")

    harness_load_failure = bool(
        n_trials_total > 0
        and trial_n_exception == n_trials_total
        and len(harness_load_failure_reasons) == n_trials_total
    )
    harness_load_failure_reason = (
        "; ".join(sorted(set(harness_load_failure_reasons)))
        if harness_load_failure
        else None
    )

    result = {
        "pass_rate": pass_rate,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_exception": n_exception,
        "n_total": n_total,
        "k": k,
        "exception_types": exception_types,
        "task_results": task_results,
        "trial_counts": {task: len(trials) for task, trials in task_trials.items()},
        "infrastructure_error_tasks": sorted(infrastructure_error_tasks),
        "verifier_execution_timeout_tasks": sorted(verifier_execution_timeout_tasks),
        "invalid_result_tasks": sorted(invalid_result_tasks),
        "timeout_tasks": timeout_tasks,
        "harness_load_failure": harness_load_failure,
        "harness_load_failure_reason": harness_load_failure_reason,
    }

    if k > 1:
        result["per_task_rollouts"] = per_task_rollouts
        result["pass_at_k"] = pass_at_k_metrics
        result["trial_stats"] = {
            "n_pass": trial_n_pass,
            "n_fail": trial_n_fail,
            "n_exception": trial_n_exception,
            "n_total": n_trials_total,
            "trial_pass_rate": trial_n_pass / n_trials_total if n_trials_total > 0 else 0.0,
        }

    return result


# ---------------------------------------------------------------------------
# Phase 2.4: Task Stability Tracking (Cross-Iteration)
# ---------------------------------------------------------------------------

def load_task_history(exp_dir: Path) -> dict:
    """Load cross-iteration task result history.

    Returns dict:
      task_name -> list[(iteration, "pass"|"fail"|"exception")]
    """
    history_path = exp_dir / "task_history.json"
    if history_path.exists():
        return json.loads(history_path.read_text(encoding="utf-8"))
    return {}


def save_task_history(exp_dir: Path, history: dict) -> None:
    """Persist task result history."""
    history_path = exp_dir / "task_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def update_task_history(exp_dir: Path, iteration: int, task_results: dict,
                        per_task_rollouts: dict | None = None) -> dict:
    """Update task history with current iteration results, return updated full history.

    Each entry is [iteration, result] or [iteration, result, rollout_info] when k>1.
    rollout_info = {n_pass, n_fail, n_exception, total}.
    """
    history = load_task_history(exp_dir)
    for task_name, result in task_results.items():
        if task_name not in history:
            history[task_name] = []
        existing_iters = {entry[0] for entry in history[task_name]}
        if iteration not in existing_iters:
            if per_task_rollouts and task_name in per_task_rollouts:
                history[task_name].append([iteration, result, per_task_rollouts[task_name]])
            else:
                history[task_name].append([iteration, result])
    save_task_history(exp_dir, history)
    return history


def compute_task_stability(task_history: dict, min_iterations: int = 3) -> dict:
    """Compute stability classification for each task based on historical data.

    Returns dict:
      stable_pass:      list[task_name] - Passed in all iterations that reached verifier
      stable_fail:      list[task_name] - Failed in all iterations that reached verifier
      unstable:         list[task_name] - Flipped between pass and fail (>=min_iterations data points)
      possibly_unstable: list[task_name] - Has both pass and fail but insufficient data (<min_iterations)
      infra_only:       list[task_name] - All exceptions, never reached verifier
    """
    stable_pass = []
    stable_fail = []
    unstable = []
    possibly_unstable = []
    infra_only = []

    for task_name, entries in task_history.items():
        verdicts = [e[1] for e in entries if e[1] in ("pass", "fail")]
        exceptions = [e[1] for e in entries if e[1] == "exception"]

        if not verdicts:
            if exceptions:
                infra_only.append(task_name)
            continue

        has_pass = "pass" in verdicts
        has_fail = "fail" in verdicts

        if has_pass and has_fail:
            if len(verdicts) >= min_iterations:
                unstable.append(task_name)
            else:
                possibly_unstable.append(task_name)
        elif has_pass and not has_fail:
            stable_pass.append(task_name)
        elif has_fail and not has_pass:
            stable_fail.append(task_name)

    return {
        "stable_pass": sorted(stable_pass),
        "stable_fail": sorted(stable_fail),
        "unstable": sorted(unstable),
        "possibly_unstable": sorted(possibly_unstable),
        "infra_only": sorted(infra_only),
    }


def compute_iteration_diff(current_results: dict, prev_results: dict | None,
                           current_rollouts: dict | None = None,
                           prev_rollouts: dict | None = None) -> dict | None:
    """Compare current and previous iteration task results, compute the full 9-state transition matrix.

    When rollout data is available (k>1), also subdivides stable_fail into
    rollout_improved / rollout_regressed / rollout_unchanged, and annotates
    each task with (prev_pass_count, cur_pass_count, k) in rollout_details.
    """
    if prev_results is None:
        return None

    flipped = []           # fail -> pass (real capability improvement)
    regressed = []         # pass -> fail (real capability regression)
    infra_recovered = []   # exception -> pass (infra recovery)
    infra_lost = []        # pass -> exception (infra failure)
    stable_pass = []       # pass -> pass (consistently passing)
    stable_fail = []       # fail -> fail (consistently failing)
    exception_to_fail = [] # exception -> fail (infra recovered but task still fails, new optimization target)
    fail_to_exception = [] # fail -> exception (infra failure coverage)
    exception_stable = []  # exception -> exception (persistent infra error)

    rollout_improved = []  # fail -> fail but more rollouts passing
    rollout_regressed = [] # fail -> fail but fewer rollouts passing
    rollout_unchanged = [] # fail -> fail with same rollout pass count
    rollout_details = {}   # task -> (prev_n_pass, cur_n_pass, total)

    has_rollouts = bool(current_rollouts and prev_rollouts)

    all_tasks = set(current_results) | set(prev_results)
    for task in sorted(all_tasks):
        cur = current_results.get(task, "exception")
        prev = prev_results.get(task, "exception")

        if has_rollouts and (task in current_rollouts or task in prev_rollouts):
            cur_ro = current_rollouts.get(task, {})
            prev_ro = prev_rollouts.get(task, {})
            cur_np = cur_ro.get("n_pass", 0)
            prev_np = prev_ro.get("n_pass", 0)
            total = cur_ro.get("total", prev_ro.get("total", 0))
            rollout_details[task] = (prev_np, cur_np, total)

        if prev == cur == "pass":
            stable_pass.append(task)
        elif prev == cur == "fail":
            if has_rollouts and task in rollout_details:
                prev_np, cur_np, _ = rollout_details[task]
                if cur_np > prev_np:
                    rollout_improved.append(task)
                elif cur_np < prev_np:
                    rollout_regressed.append(task)
                else:
                    rollout_unchanged.append(task)
            stable_fail.append(task)
        elif prev == cur == "exception":
            exception_stable.append(task)
        elif prev == "fail" and cur == "pass":
            flipped.append(task)
        elif prev == "pass" and cur == "fail":
            regressed.append(task)
        elif prev == "exception" and cur == "pass":
            infra_recovered.append(task)
        elif prev == "pass" and cur == "exception":
            infra_lost.append(task)
        elif prev == "exception" and cur == "fail":
            exception_to_fail.append(task)
        elif prev == "fail" and cur == "exception":
            fail_to_exception.append(task)

    return {
        "flipped": flipped,
        "regressed": regressed,
        "net": len(flipped) - len(regressed),
        "infra_recovered": infra_recovered,
        "infra_lost": infra_lost,
        "stable_pass": stable_pass,
        "stable_fail": stable_fail,
        "exception_to_fail": exception_to_fail,
        "fail_to_exception": fail_to_exception,
        "exception_stable": exception_stable,
        "rollout_improved": rollout_improved,
        "rollout_regressed": rollout_regressed,
        "rollout_unchanged": rollout_unchanged,
        "rollout_details": rollout_details,
    }


# ---------------------------------------------------------------------------
# Phase 2.3.5: Trajectory Info Pre-extraction (reduce evolve agent redundant file reads)
# ---------------------------------------------------------------------------

_TRIAL_SUFFIX_RE = re.compile(r"__[A-Za-z0-9]{6,}$")


def _find_trial_dir(job_dir: Path, task_name: str) -> Path | None:
    """Find the corresponding trial directory by task name."""
    for d in job_dir.iterdir():
        if d.is_dir() and _TRIAL_SUFFIX_RE.sub("", d.name) == task_name:
            return d
    return None


def _truncate(s: str, max_len: int = 200) -> str:
    if len(s) <= max_len:
        return s
    return s[:max_len] + "..."


def _extract_error_type_from_trace(trace: str) -> str:
    """Extract error type name from pytest traceback."""
    if not trace:
        return "Unknown"
    for line in reversed(trace.strip().splitlines()):
        stripped = line.strip()
        if stripped.startswith("E "):
            stripped = stripped[2:].strip()
        m = re.match(r"^([A-Za-z_][\w.]*(?:Error|Exception|Failure|Timeout))\b", stripped)
        if m:
            return m.group(1).rsplit(".", 1)[-1]
    return "Unknown"


def _extract_error_detail(trace: str, max_len: int = 300) -> str:
    """Extract key error lines from pytest trace (assertion details starting with E)."""
    if not trace:
        return ""
    e_lines = []
    for line in trace.strip().splitlines():
        stripped = line.strip()
        if stripped.startswith("E "):
            e_lines.append(stripped[2:].strip())
    if e_lines:
        return _truncate("\n".join(e_lines[:3]), max_len)
    lines = trace.strip().splitlines()
    return _truncate(lines[-1].strip(), max_len) if lines else ""


def extract_verifier_failures(job_dir: Path, task_results: dict,
                              max_detail: int = 30) -> dict:
    """Extract verifier errors for failed tasks from ctrf.json and cluster by error type.

    Returns:
      per_task:  {task_name: {test_name, error_type, error_detail}}
      clusters:  {error_type: [task_names]}
    """
    failed_tasks = [t for t, r in task_results.items() if r == "fail"]
    if not failed_tasks:
        return {"per_task": {}, "clusters": {}}

    per_task: dict[str, dict] = {}
    clusters: dict[str, list[str]] = {}

    for task_name in sorted(failed_tasks)[:max_detail]:
        trial_dir = _find_trial_dir(job_dir, task_name)
        if not trial_dir:
            continue

        ctrf_path = trial_dir / "verifier" / "ctrf.json"
        if not ctrf_path.exists():
            continue

        try:
            ctrf = json.loads(ctrf_path.read_text(encoding="utf-8"))
            tests = ctrf.get("results", {}).get("tests", [])
            failed_tests = [t for t in tests if t.get("status") == "failed"]
            if not failed_tests:
                continue

            ft = failed_tests[0]
            trace = ft.get("trace", "")
            message = ft.get("message", "")
            error_type = _extract_error_type_from_trace(trace)
            error_detail = _extract_error_detail(trace) or _truncate(message, 200)

            per_task[task_name] = {
                "test_name": ft.get("name", ""),
                "error_type": error_type,
                "error_detail": error_detail,
            }
            clusters.setdefault(error_type, []).append(task_name)
        except (json.JSONDecodeError, KeyError, IndexError):
            continue

    return {"per_task": per_task, "clusters": clusters}


def extract_agent_behavior_stats(job_dir: Path, task_results: dict) -> dict:
    """Extract agent behavior statistics from nexau_in_memory_tracer.cleaned.json.

    Returns:
      per_task:              {task_name: {result, n_llm_calls, n_tool_calls, tool_usage, ...}}
      comparison:            Average comparison between pass vs fail groups
      possibly_hit_max_turns: List of tasks that possibly hit the max turns limit
    """
    per_task: dict[str, dict] = {}

    for task_name, result in sorted(task_results.items()):
        if result == "exception":
            continue
        trial_dir = _find_trial_dir(job_dir, task_name)
        if not trial_dir:
            continue

        tracer_path = trial_dir / "agent" / "nexau_in_memory_tracer.cleaned.json"
        if not tracer_path.exists():
            continue

        try:
            spans = json.loads(tracer_path.read_text(encoding="utf-8"))
            root = spans[0] if spans else {}

            n_llm = 0
            n_tool = 0
            tool_usage: dict[str, int] = {}
            n_tool_errors = 0
            last_tool = ""

            for child in root.get("children", []):
                ctype = child.get("type", "")
                if ctype == "LLM":
                    n_llm += 1
                elif ctype == "TOOL":
                    n_tool += 1
                    tname = child.get("name", "unknown")
                    tool_usage[tname] = tool_usage.get(tname, 0) + 1
                    if child.get("error"):
                        n_tool_errors += 1
                    last_tool = tname

            per_task[task_name] = {
                "result": result,
                "n_llm_calls": n_llm,
                "n_tool_calls": n_tool,
                "tool_usage": tool_usage,
                "n_tool_errors": n_tool_errors,
                "duration_s": round((root.get("duration_ms") or 0) / 1000, 1),
                "last_tool": last_tool,
            }
        except (json.JSONDecodeError, KeyError, IndexError):
            continue

    pass_stats = [s for s in per_task.values() if s["result"] == "pass"]
    fail_stats = [s for s in per_task.values() if s["result"] == "fail"]

    def _avg(items: list[dict], key: str) -> float:
        vals = [i[key] for i in items]
        return round(sum(vals) / len(vals), 1) if vals else 0.0

    fail_llm = [s["n_llm_calls"] for s in per_task.values() if s["result"] != "pass"]
    fail_max_llm = max(fail_llm) if fail_llm else 0
    hit_max = [t for t, s in per_task.items()
               if s["result"] != "pass" and s["n_llm_calls"] >= fail_max_llm and fail_max_llm > 5]

    return {
        "per_task": per_task,
        "comparison": {
            "pass_avg_llm_calls": _avg(pass_stats, "n_llm_calls"),
            "pass_avg_tool_calls": _avg(pass_stats, "n_tool_calls"),
            "pass_avg_duration_s": _avg(pass_stats, "duration_s"),
            "fail_avg_llm_calls": _avg(fail_stats, "n_llm_calls"),
            "fail_avg_tool_calls": _avg(fail_stats, "n_tool_calls"),
            "fail_avg_duration_s": _avg(fail_stats, "duration_s"),
            "n_pass": len(pass_stats),
            "n_fail": len(fail_stats),
        },
        "possibly_hit_max_turns": hit_max,
    }


# ---------------------------------------------------------------------------
# Phase 2.5b: Update evolution_history.md
# ---------------------------------------------------------------------------

def update_history_before(exp_dir: Path, iteration: int, computed_stats: dict,
                          job_dir: Path, diff: dict | None = None,
                          comparison_label: str | None = None) -> None:
    """Before evolve agent runs, append current iteration evaluation results to evolution_history.md.

    Includes per-task pass/fail, cross-iteration changes (flipped/regressed) and retention rate.
    """
    history_path = exp_dir / "evolution_history.md"

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    exc_types = computed_stats.get("exception_types", {})
    exc_str = ", ".join(f"{ek}: {ev}" for ek, ev in exc_types.items()) if exc_types else "None"
    k = computed_stats.get("k", 1)

    if not history_path.exists():
        history_path.write_text("# Agentic Harness Engineering Evolution History\n\n", encoding="utf-8")

    task_results = computed_stats.get("task_results", {})

    lines = []
    lines.append(f"## Iteration {iteration} — {now}")
    if k > 1:
        trial_stats = computed_stats.get("trial_stats", {})
        pass_at_k_data = computed_stats.get("pass_at_k", {})
        pass_at_rates = pass_at_k_data.get("pass_at", {}) if pass_at_k_data else {}
        lines.append(f"- **Evaluation** (each task x{k} rollouts)")
        if pass_at_rates:
            pak_str = " | ".join(f"pass@{i}={pass_at_rates[i]:.1%}" for i in sorted(pass_at_rates))
            lines.append(f"- {pak_str}")
        else:
            lines.append(f"- Pass rate (pass@1): {computed_stats['pass_rate']:.1%}")
        per_task_rollouts = computed_stats.get("per_task_rollouts", {})
        pass_count_dist = collections.Counter()
        for t, r in task_results.items():
            if r == "fail":
                np_ = per_task_rollouts.get(t, {}).get("n_pass", 0)
                pass_count_dist[np_] += 1
        breakdown_parts = []
        breakdown_parts.append(f"{computed_stats['n_pass']} tasks passed all {k} rollouts")
        for np_count in sorted(pass_count_dist.keys(), reverse=True):
            if np_count > 0:
                breakdown_parts.append(f"{pass_count_dist[np_count]} tasks passed {np_count} of {k} rollouts")
        n_all_fail = pass_count_dist.get(0, 0)
        breakdown_parts.append(f"{n_all_fail} tasks failed all {k} rollouts")
        breakdown_parts.append(f"{computed_stats['n_exception']} tasks hit exception")
        lines.append(f"- {computed_stats['n_total']} tasks breakdown: {'; '.join(breakdown_parts)}")
        if trial_stats:
            lines.append(f"- Per-trial pass rate: {trial_stats['trial_pass_rate']:.1%} ({trial_stats['n_pass']}/{trial_stats['n_total']} trials)")
    else:
        lines.append(f"- Pass rate: {computed_stats['pass_rate']:.1%} ({computed_stats['n_pass']}/{computed_stats['n_total']})")

    if diff is not None:
        n_regressed = len(diff.get("regressed", []))
        n_stable_pass = len(diff.get("stable_pass", []))
        n_prev_pass_tested = n_stable_pass + n_regressed
        if n_prev_pass_tested > 0:
            retention_rate = n_stable_pass / n_prev_pass_tested
            comparison_source = comparison_label or "last iteration"
            lines.append(
                f"- Regressions: {n_regressed} (passed {comparison_source} -> "
                "failed this iteration)"
            )
            lines.append(
                f"- Retention rate: {retention_rate:.1%} "
                f"({n_stable_pass}/{n_prev_pass_tested} tasks passed in "
                f"{comparison_source} and still pass)"
            )

    lines.append(f"- Exception stats: {exc_str}")
    lines.append(f"- Job directory: `{job_dir.name}`")

    pass_tasks = sorted(t for t, r in task_results.items() if r == "pass")
    fail_tasks = sorted(t for t, r in task_results.items() if r == "fail")
    exc_tasks = sorted(t for t, r in task_results.items() if r == "exception")

    lines.append("\n### Task Details")
    if k > 1:
        per_task_rollouts = computed_stats.get("per_task_rollouts", {})
        partial_pass_tasks = sorted(t for t in fail_tasks if per_task_rollouts.get(t, {}).get("n_pass", 0) > 0)
        all_fail_tasks = sorted(t for t in fail_tasks if per_task_rollouts.get(t, {}).get("n_pass", 0) == 0)

        lines.append(f"- ✅ All passed ({len(pass_tasks)}): {', '.join(pass_tasks) if pass_tasks else 'None'}")
        if partial_pass_tasks:
            partial_strs = [f"{t} ({per_task_rollouts[t]['n_pass']}/{per_task_rollouts[t]['total']})" for t in partial_pass_tasks]
            lines.append(f"- 🔶 Partial pass ({len(partial_pass_tasks)}): {', '.join(partial_strs)}")
        lines.append(f"- ❌ All failed ({len(all_fail_tasks)}): {', '.join(all_fail_tasks) if all_fail_tasks else 'None'}")
        lines.append(f"- ⚠️ Exception ({len(exc_tasks)}): {', '.join(exc_tasks[:15]) if exc_tasks else 'None'}")
    else:
        lines.append(f"- ✅ Passed ({len(pass_tasks)}): {', '.join(pass_tasks) if pass_tasks else 'None'}")
        lines.append(f"- ❌ Failed ({len(fail_tasks)}): {', '.join(fail_tasks) if fail_tasks else 'None'}")
        lines.append(f"- ⚠️ Exception ({len(exc_tasks)}): {', '.join(exc_tasks[:15]) if exc_tasks else 'None'}")

    if diff is not None:
        rollout_details = diff.get("rollout_details", {})

        def _fmt_task(t: str) -> str:
            """Format task name, appending rollout change annotation if available."""
            if t not in rollout_details:
                return t
            prev_np, cur_np, total = rollout_details[t]
            return f"{t} ({prev_np}/{total}->{cur_np}/{total})"

        def _fmt_tasks(tasks: list) -> str:
            return ", ".join(_fmt_task(t) for t in tasks) if tasks else "None"

        if comparison_label:
            lines.append(
                f"\n### Paired Changes ({comparison_label} -> iteration {iteration})"
            )
        else:
            lines.append(
                f"\n### Cross-Iteration Changes (iteration {iteration-1} -> {iteration})"
            )
        if k > 1 and rollout_details:
            if diff.get("flipped"):
                lines.append(f"- 🎉 fail->all-pass ({len(diff['flipped'])}): {_fmt_tasks(diff['flipped'])}")
            if diff.get("regressed"):
                lines.append(f"- 🔴 all-pass->fail ({len(diff['regressed'])}): {_fmt_tasks(diff['regressed'])}")
            if diff.get("stable_pass"):
                lines.append(f"- 🛡️ Stable all-pass ({len(diff['stable_pass'])}): {', '.join(diff['stable_pass'])}")
            if diff.get("rollout_improved"):
                lines.append(f"- 📈 Rollout improved, still not all-pass ({len(diff['rollout_improved'])}): {_fmt_tasks(diff['rollout_improved'])}")
            if diff.get("rollout_regressed"):
                lines.append(f"- 📉 Rollout regressed, still not all-pass ({len(diff['rollout_regressed'])}): {_fmt_tasks(diff['rollout_regressed'])}")
            if diff.get("rollout_unchanged"):
                lines.append(f"- 📌 Stable fail, same rollout results ({len(diff['rollout_unchanged'])}): {_fmt_tasks(diff['rollout_unchanged'])}")
            if diff.get("exception_to_fail"):
                lines.append(f"- 🆕 exception->fail ({len(diff['exception_to_fail'])}): {_fmt_tasks(diff['exception_to_fail'])}")
            if diff.get("infra_recovered"):
                lines.append(f"- exception->pass ({len(diff['infra_recovered'])}): {_fmt_tasks(diff['infra_recovered'])}")
            if diff.get("infra_lost"):
                lines.append(f"- pass->exception ({len(diff['infra_lost'])}): {_fmt_tasks(diff['infra_lost'])}")
            if diff.get("fail_to_exception"):
                lines.append(f"- fail->exception ({len(diff['fail_to_exception'])}): {_fmt_tasks(diff['fail_to_exception'])}")
        else:
            if diff.get("flipped"):
                lines.append(f"- 🎉 fail->pass ({len(diff['flipped'])}): {', '.join(diff['flipped'])}")
            if diff.get("regressed"):
                lines.append(f"- 🔴 pass->fail ({len(diff['regressed'])}): {', '.join(diff['regressed'])}")
            if diff.get("stable_pass"):
                lines.append(f"- 🛡️ Stable pass ({len(diff['stable_pass'])}): {', '.join(diff['stable_pass'])}")
            if diff.get("stable_fail"):
                lines.append(f"- 📌 Stable fail ({len(diff['stable_fail'])}): {', '.join(diff['stable_fail'])}")
            if diff.get("exception_to_fail"):
                lines.append(f"- 🆕 exception->fail ({len(diff['exception_to_fail'])}): {', '.join(diff['exception_to_fail'])}")
            if diff.get("infra_recovered"):
                lines.append(f"- exception->pass ({len(diff['infra_recovered'])}): {', '.join(diff['infra_recovered'])}")
            if diff.get("infra_lost"):
                lines.append(f"- pass->exception ({len(diff['infra_lost'])}): {', '.join(diff['infra_lost'])}")
            if diff.get("fail_to_exception"):
                lines.append(f"- fail->exception ({len(diff['fail_to_exception'])}): {', '.join(diff['fail_to_exception'])}")

    lines.append("")
    entry = "\n".join(lines) + "\n"

    with open(history_path, "a", encoding="utf-8") as f:
        f.write(entry)

    print(f"[history] Appended iteration {iteration} evaluation results")


def save_evolve_summary(iteration_dir: Path, iteration: int, evolve_result: str) -> None:
    """Save the evolve agent's final output to the iteration directory."""
    evolve_dir = iteration_dir / "evolve"
    evolve_dir.mkdir(parents=True, exist_ok=True)
    summary_path = evolve_dir / "evolve_summary.md"
    content = evolve_result.strip() if evolve_result else "(no output)"
    header = f"# Iteration {iteration} — Evolve Agent Output\n\n"
    summary_path.write_text(header + content + "\n", encoding="utf-8")
    print(f"[summary] Saved evolve output -> {summary_path.relative_to(iteration_dir.parent.parent)}")


def update_history_after(exp_dir: Path, iteration: int, evolve_result: str) -> None:
    """After evolve agent runs, append change summary to evolution_history.md."""
    history_path = exp_dir / "evolution_history.md"

    summary = evolve_result.strip() if evolve_result else "(no output)"

    with open(history_path, "a", encoding="utf-8") as f:
        f.write(f"**Evolve Agent Output:**\n\n{summary}\n\n---\n\n")

    print(f"[history] Appended iteration {iteration} evolution results")


# ---------------------------------------------------------------------------
# Phase 2.6: Update iteration_scores
# ---------------------------------------------------------------------------

def update_iteration_scores(exp_dir: Path, config: dict, iteration: int,
                            pass_rate: float, n_pass: int, n_total: int,
                            job_dir: Path, *,
                            n_exception: int = 0,
                            stats: dict | None = None,
                            timing: dict | None = None,
                            evaluation_role: str | None = None,
                            paired_validation: dict | None = None) -> None:
    """Append current iteration scores to iteration_scores.yaml and regenerate .md."""
    scores_path = exp_dir / "iteration_scores.yaml"
    k = (stats or {}).get("k", 1)

    if scores_path.exists():
        with open(scores_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    else:
        meta_name = config.get("_meta", {}).get("_name", exp_dir.name)
        data = {
            "experiment": meta_name,
            "model": config.get("harbor", {}).get("model", ""),
            "scores": [],
        }

    n_fail = n_total - n_pass - n_exception

    entry = {
        "iteration": iteration,
        "pass_rate": round(pass_rate, 4),
        "k": k,
        "evidence_source": "batch_trajectory",
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "job_dir": str(job_dir.relative_to(exp_dir)),
    }

    if timing:
        entry["timing"] = timing
    if evaluation_role:
        entry["evaluation_role"] = evaluation_role
    if paired_validation:
        baseline_stats = paired_validation.get("baseline_stats", {}) or {}
        challenger_stats = paired_validation.get("validation_stats", {}) or {}
        entry["paired_validation"] = {
            "candidate_id": paired_validation.get("candidate_id"),
            "action": paired_validation.get("action"),
            "reason": paired_validation.get("reason"),
            "baseline_pass_rate": round(
                float(baseline_stats.get("pass_rate", 0.0)), 4
            ),
            "challenger_pass_rate": round(
                float(challenger_stats.get("pass_rate", 0.0)), 4
            ),
            "pass_rate_delta": round(
                float(challenger_stats.get("pass_rate", 0.0))
                - float(baseline_stats.get("pass_rate", 0.0)),
                4,
            ),
            "baseline_job_dir": paired_validation.get("baseline_job_dir"),
            "validation_job_dir": paired_validation.get("validation_job_dir"),
            "validation_trajectory_dir": paired_validation.get(
                "validation_trajectory_dir"
            ),
        }

    if k > 1 and stats:
        per_task_rollouts = stats.get("per_task_rollouts", {})
        task_results = stats.get("task_results", {})
        pass_count_dist = collections.Counter()
        for t, r in task_results.items():
            if r == "pass":
                pass_count_dist[k] += 1
            elif r == "exception":
                pass_count_dist["exception"] += 1
            else:
                np_ = per_task_rollouts.get(t, {}).get("n_pass", 0)
                pass_count_dist[np_] += 1
        tasks_entry = {"total": n_total}
        for i in range(k, -1, -1):
            tasks_entry[f"passed_{i}_of_{k}"] = pass_count_dist.get(i, 0)
        tasks_entry["all_exception"] = pass_count_dist.get("exception", 0)
        entry["tasks"] = tasks_entry
        trial_stats = stats.get("trial_stats", {})
        if trial_stats:
            entry["trials"] = {
                "total": trial_stats["n_total"],
                "pass": trial_stats["n_pass"],
                "fail": trial_stats["n_fail"],
                "exception": trial_stats["n_exception"],
                "pass_rate": round(trial_stats["trial_pass_rate"], 4),
            }
        pass_at_k_data = stats.get("pass_at_k", {})
        if pass_at_k_data:
            entry["pass_at"] = {i: round(v, 4) for i, v in pass_at_k_data["pass_at"].items()}
    else:
        entry["tasks"] = {
            "total": n_total,
            "pass": n_pass,
            "fail": n_fail,
            "exception": n_exception,
        }

    # Finalization may be replayed after a crash.  Replace the same logical
    # score instead of appending a duplicate entry.
    scores = data.setdefault("scores", [])
    replacement_index = next(
        (
            index
            for index, existing in enumerate(scores)
            if existing.get("iteration") == iteration
            and existing.get("evaluation_role") == evaluation_role
        ),
        None,
    )
    if replacement_index is None:
        scores.append(entry)
    else:
        scores[replacement_index] = entry

    temporary = scores_path.with_suffix(".yaml.tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    temporary.replace(scores_path)

    regenerate_scores_md(exp_dir, data)
    print(f"[scores] Updated iteration_scores (iteration {iteration})")


def regenerate_scores_md(exp_dir: Path, data: dict | None = None) -> None:
    """Regenerate iteration_scores.md from iteration_scores.yaml (or provided data dict)."""
    if data is None:
        scores_path = exp_dir / "iteration_scores.yaml"
        if not scores_path.exists():
            return
        with open(scores_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    scores = data.get("scores", [])
    if not scores:
        md_path = exp_dir / "iteration_scores.md"
        md_path.write_text(f"# {data.get('experiment', '')} Iteration Scores\n\n(no data)\n", encoding="utf-8")
        return

    k = scores[0].get("k", 1)
    md_path = exp_dir / "iteration_scores.md"
    if k > 1:
        task_col_headers = " | ".join(f"{i}/{k}" for i in range(k, -1, -1)) + " | Exc"
        task_col_seps = " | ".join("---" for _ in range(k + 1)) + " | ---"
        lines = [
            f"# {data['experiment']} Iteration Scores (k={k})\n",
            "| Iter | " + " | ".join(f"pass@{i}" for i in range(1, k + 1))
            + f" | Tasks | {task_col_headers}"
            + " | Trials | Trial P | Trial F | Trial E | Time |",
            "|------|" + " | ".join("------" for _ in range(1, k + 1))
            + f" | ----- | {task_col_seps}"
            + " | ------ | ------ | ------ | ------ | ------|",
        ]
        for s in scores:
            ts = s.get("timestamp", "")[:16].replace("T", " ")
            s_pass_at = s.get("pass_at", {})
            tasks = s.get("tasks", {})
            trials = s.get("trials", {})

            pak_cells = ""
            for i in range(1, k + 1):
                val = s_pass_at.get(i, s_pass_at.get(str(i), 0))
                pak_cells += f" {val:.1%} |"

            t_total = tasks.get("total", s.get("n_total", 0))
            task_dist_cells = ""
            for i in range(k, -1, -1):
                key = f"passed_{i}_of_{k}"
                if key in tasks:
                    task_dist_cells += f" {tasks[key]} |"
                elif i == k:
                    task_dist_cells += f" {tasks.get('all_pass', s.get('n_pass', 0))} |"
                elif i == 0:
                    task_dist_cells += f" {tasks.get('all_fail', s.get('n_fail', 0))} |"
                else:
                    task_dist_cells += " ? |"
            t_exc = tasks.get("all_exception", tasks.get("exception", s.get("n_exception", 0)))
            task_dist_cells += f" {t_exc} |"

            if trials:
                tr_total = trials.get("total", s.get("n_trials", 0))
                tr_pass = trials.get("pass", "?")
                tr_fail = trials.get("fail", "?")
                tr_exc = trials.get("exception", "?")
            else:
                tr_total = s.get("n_trials", 0)
                tr_pass = "?"
                tr_fail = "?"
                tr_exc = "?"

            row = (
                f"| {s['iteration']} |{pak_cells}"
                f" {t_total} |{task_dist_cells}"
                f" {tr_total} | {tr_pass} | {tr_fail} | {tr_exc} | {ts} |"
            )
            lines.append(row)
    else:
        has_timing = any(s.get("timing") for s in scores)

        header = "| Iter | Pass Rate | Pass | Fail | Exc | Total"
        sep = "|------|-----------|------|------|-----|------"
        if has_timing:
            header += " | Duration | Eval | Evidence | Evolve"
            sep += " | -------- | ---- | -------- | ------"
        header += " | Time |"
        sep += " | ------|"

        lines = [
            f"# {data['experiment']} Iteration Scores\n",
            header,
            sep,
        ]
        for s in scores:
            ts = s.get("timestamp", "")[:16].replace("T", " ")
            rate = s.get("pass_rate", 0)
            tasks = s.get("tasks", {})
            t_pass = tasks.get("pass", s.get("n_pass", 0))
            t_fail = tasks.get("fail", s.get("n_fail", 0))
            t_exception = tasks.get("exception", s.get("n_exception", 0))
            t_total = tasks.get("total", s.get("n_total", 0))
            row = f"| {s['iteration']} | {rate:.1%} | {t_pass} | {t_fail} | {t_exception} | {t_total}"

            if has_timing:
                t = s.get("timing", {})
                total = t.get("total_min", "")
                ev = t.get("eval_min", "")
                evidence = t.get("evidence_min", "")
                evo = t.get("evolve_min", "")
                row += f" | {total}m | {ev}m | {evidence}m | {evo}m" if total else " | - | - | - | -"

            row += f" | {ts} |"
            lines.append(row)

    if len(scores) >= 2:
        first_rate = scores[0].get("pass_rate", 0)
        last_rate = scores[-1].get("pass_rate", 0)
        diff_val = last_rate - first_rate
        lines.append(
            f"\nPass rate trend: {first_rate:.1%} -> {last_rate:.1%} "
            f"({'+' if diff_val >= 0 else ''}{diff_val*100:.1f}pp over {len(scores)} iterations)"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Resume Metadata
# ---------------------------------------------------------------------------

def rollback_experiment_metadata(
    exp_dir: Path,
    start_iteration: int,
    *,
    preserve_start_reservation: bool = False,
) -> None:
    """Roll back experiment-level metadata files so they only contain entries
    for iterations *before* ``start_iteration``.

    Affected files:
      - iteration_scores.yaml / iteration_scores.md
      - task_history.json
      - evolution_history.md
      - change_manifest.json  (restored from the prior iteration's archive)
      - best_ever.json        (recalculated from remaining scores)
    """
    import re as _re

    # -- iteration_scores.yaml / .md ------------------------------------------
    scores_path = exp_dir / "iteration_scores.yaml"
    if scores_path.exists():
        with open(scores_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        original_len = len(data.get("scores", []))
        data["scores"] = [s for s in data.get("scores", []) if s.get("iteration", 0) < start_iteration]
        with open(scores_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        regenerate_scores_md(exp_dir, data)
        print(f"[resume] Rolled back iteration_scores: {original_len} -> {len(data['scores'])} entries (kept iterations < {start_iteration})")

    # -- task_history.json ----------------------------------------------------
    th_path = exp_dir / "task_history.json"
    if th_path.exists():
        with open(th_path, encoding="utf-8") as f:
            history = json.load(f)
        for task_name in list(history.keys()):
            history[task_name] = [e for e in history[task_name] if e[0] < start_iteration]
            if not history[task_name]:
                del history[task_name]
        with open(th_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        print(f"[resume] Rolled back task_history.json (kept iterations < {start_iteration})")

    # -- evolution_history.md -------------------------------------------------
    eh_path = exp_dir / "evolution_history.md"
    if eh_path.exists():
        content = eh_path.read_text(encoding="utf-8")
        earliest_cut = None
        for m in _re.finditer(r"^## Iteration (\d+)\b", content, _re.MULTILINE):
            if int(m.group(1)) >= start_iteration:
                earliest_cut = m.start()
                break
        if earliest_cut is not None:
            truncated = content[:earliest_cut].rstrip() + "\n"
            eh_path.write_text(truncated, encoding="utf-8")
            print(f"[resume] Truncated evolution_history.md (removed entries for iterations >= {start_iteration})")
        else:
            print(f"[resume] evolution_history.md has no entries for iterations >= {start_iteration}, left as-is")

    # -- change_manifest.json -------------------------------------------------
    manifest_path = exp_dir / "change_manifest.json"
    if start_iteration > 1:
        prev_iter = start_iteration - 1
        archived = exp_dir / "runs" / f"iteration_{prev_iter:03d}" / "evolve" / "change_manifest.json"
        if archived.exists():
            shutil.copy2(archived, manifest_path)
            print(f"[resume] Restored change_manifest.json from iteration {prev_iter} archive")
        elif manifest_path.exists():
            manifest_path.unlink()
            print(f"[resume] Removed stale change_manifest.json (no archive for iteration {prev_iter})")
    elif manifest_path.exists():
        manifest_path.unlink()
        print("[resume] Removed change_manifest.json (resuming from iteration 1)")

    # -- best_ever.json -------------------------------------------------------
    best_path = exp_dir / "best_ever.json"
    if scores_path.exists():
        with open(scores_path, encoding="utf-8") as f:
            remaining = yaml.safe_load(f) or {}
        remaining_scores = remaining.get("scores", [])
        if remaining_scores:
            best_score = max(remaining_scores, key=lambda s: s.get("pass_rate", 0))
            best = {
                "iteration": best_score["iteration"],
                "pass_rate": best_score["pass_rate"],
            }
            if "k" in best_score:
                best["k"] = best_score["k"]
            if "tasks" in best_score:
                best["tasks"] = best_score["tasks"]
            if "trials" in best_score:
                best["trials"] = best_score["trials"]
            if "pass_at" in best_score:
                best["pass_at"] = best_score["pass_at"]
            with open(best_path, "w", encoding="utf-8") as f:
                json.dump(best, f, ensure_ascii=False, indent=2)
            print(f"[resume] Recalculated best_ever.json -> iteration {best['iteration']} ({best['pass_rate']:.1%})")
        elif best_path.exists():
            best_path.unlink()
            print("[resume] Removed best_ever.json (no scores remaining)")
    elif best_path.exists():
        best_path.unlink()
        print("[resume] Removed best_ever.json (no scores file)")

    rollback_atomic_metadata(exp_dir, start_iteration)
    archive_future_iteration_snapshots(exp_dir, start_iteration)
    if restore_dynamic_boundary_state(exp_dir, start_iteration):
        print(
            f"[resume] Restored dynamic modification boundary for iteration "
            f"{start_iteration}"
        )
    rollback_task_schedule(
        exp_dir,
        start_iteration,
        preserve_start_reservation=preserve_start_reservation,
    )
    rollback_periodic_evaluation(exp_dir, start_iteration)

    print(f"[resume] Experiment metadata rolled back to before iteration {start_iteration}")


def archive_future_iteration_snapshots(
    exp_dir: Path, start_iteration: int
) -> list[Path]:
    """Quarantine workspace-derived snapshots from an obsolete future.

    Evaluation artifacts remain intact. Only snapshots whose contents depend on
    the Champion/Candidate lineage are moved, so a rerun of ``start_iteration``
    cannot silently reuse iteration N+1 state created by the superseded run.
    """
    archived: list[Path] = []
    runs_dir = exp_dir / "runs"
    if not runs_dir.exists():
        return archived
    snapshot_names = (
        "workspace",
        "atomic_leaves.json",
        "modification_boundary.json",
        "modification_boundary_state.json",
    )
    for iteration_dir in sorted(runs_dir.glob("iteration_*")):
        try:
            iteration = int(iteration_dir.name.rsplit("_", 1)[-1])
        except ValueError:
            continue
        if iteration <= start_iteration:
            continue
        input_dir = iteration_dir / "input"
        present = [input_dir / name for name in snapshot_names if (input_dir / name).exists()]
        if not present:
            continue
        archive_root = input_dir / "stale_resume_snapshots"
        archive_root.mkdir(parents=True, exist_ok=True)
        serial = 1
        while True:
            destination = archive_root / f"resume_from_{start_iteration:03d}_{serial:03d}"
            if not destination.exists():
                break
            serial += 1
        destination.mkdir()
        for source in present:
            shutil.move(str(source), str(destination / source.name))
            archived.append(destination / source.name)
        print(
            f"[resume] Archived stale iteration {iteration} workspace-derived "
            f"snapshots to {destination.relative_to(exp_dir)}"
        )
    return archived


# ---------------------------------------------------------------------------
# Phase 3: Invoke NexAU Evolve Agent
# ---------------------------------------------------------------------------

def build_evolution_query(
    iteration: int,
    stats: dict,
    job_dir: Path,
    iteration_dir: Path,
    prev_stats: dict | None,
    diff: dict | None,
    stability: dict | None,
    best_ever: dict | None,
    scores_trend: list[dict] | None,
    batch_trajectory_path: str | None = None,
    evolution_control: dict | None = None,
    evaluation_role: str | None = None,
    controller_state: dict | None = None,
    modification_boundary: dict | None = None,
    free_initial_boundary_exploration: bool = False,
    free_initial_boundary_read_only_paths: list[str] | None = None,
    free_initial_boundary_frontier_leaf_ids: list[str] | None = None,
    free_initial_boundary_blocked_leaf_ids: list[str] | None = None,
    free_initial_boundary_permanently_locked_leaf_ids: list[str] | None = None,
    free_initial_boundary_visit_capped_leaf_ids: list[str] | None = None,
    free_initial_boundary_visit_counts: dict[str, int] | None = None,
    free_initial_boundary_visited_count: int = 0,
    free_initial_boundary_universe_count: int = 0,
    free_initial_boundary_max_modifications_per_leaf: int = 2,
) -> str:
    """Build the evolution agent query.

    Provides concise evaluation context and a path to the complete batch
    trajectory environment. Root-cause analysis is left to the Evolve Agent.
    """
    k = stats.get("k", 1)
    lines = [f"Iteration {iteration} evaluation completed.\n"]
    lines.append(
        "Full-pool evaluation artifacts are external measurement only. Do not "
        "read or use their scores or trajectories for modification proposals, "
        "rollback, boundary changes, or working-harness selection."
    )

    # -- 1. Current Iteration Overview --
    lines.append("## 1. Current Iteration Overview")
    try:
        runs_dir = iteration_dir.parent
        results_rel = job_dir.relative_to(runs_dir.parent)
    except ValueError:
        results_rel = job_dir.name
    lines.append(f"- Results path: `{results_rel}/`")
    if evaluation_role:
        lines.append(f"- Evaluation role: **{evaluation_role}**")
        if evaluation_role == "stream":
            lines.append(
                "- This is a disjoint discovery batch. Do not interpret its score "
                "as a before/after result for a previous Harness change."
            )
        elif evaluation_role == "probation":
            lines.append(
                "- This is paired Candidate validation on the fixed probation set."
            )
        elif evaluation_role == "heldout":
            lines.append(
                "- This is held-out evidence. Report it, but do not optimize against it."
            )
    if free_initial_boundary_exploration:
        lines.append(
            "- This is one isolated exploratory pre-iteration. Start from the "
            "same immutable initial Harness H0, make at most one coherent change "
            "set, and rely "
            "only on the upcoming same-task paired rerun for validation. The "
            "candidate is discarded after this worker completes."
        )
        lines.append(
            "- Exploration has no dynamic B_t. Every leaf currently listed in "
            f"`runs/iteration_{iteration:03d}/input/atomic_leaves.json` is "
            "eligible and writable; autonomously choose one or more leaves "
            "needed by one coherent hypothesis. Attribution uses the actual "
            "semantic diff, not a declared target."
        )
        if free_initial_boundary_universe_count:
            lines.append(
                "- Actual-modification coverage before this probe: "
                f"{free_initial_boundary_visited_count}/"
                f"{free_initial_boundary_universe_count} evolvable leaves."
            )
        frontier_leaf_ids = list(
            dict.fromkeys(
                str(item)
                for item in free_initial_boundary_frontier_leaf_ids or []
                if str(item)
            )
        )
        if frontier_leaf_ids:
            lines.append(
                "- Soft exploration frontier (recommended, not a write-permission "
                "boundary): "
                + ", ".join(f"`{leaf_id}`" for leaf_id in frontier_leaf_ids)
                + ". Prefer a coherent evidence-backed change involving one of "
                "these untested leaves. If none fits the observed failures, you "
                "may modify any other eligible leaf in the inventory."
            )
        blocked_leaf_ids = list(
            dict.fromkeys(
                str(item)
                for item in free_initial_boundary_blocked_leaf_ids or []
                if str(item)
            )
        )
        if blocked_leaf_ids:
            lines.append(
                "- Retired/read-only leaf IDs (removed from the editable inventory): "
                + ", ".join(f"`{leaf_id}`" for leaf_id in blocked_leaf_ids)
                + ". Do not edit them with normal file tools."
            )
        permanently_locked_leaf_ids = list(
            dict.fromkeys(
                str(item)
                for item in free_initial_boundary_permanently_locked_leaf_ids or []
                if str(item)
            )
        )
        if permanently_locked_leaf_ids:
            lines.append(
                "  - Permanently locked after crash/code error: "
                + ", ".join(
                    f"`{leaf_id}`" for leaf_id in permanently_locked_leaf_ids
                )
                + "."
            )
        visit_capped_leaf_ids = list(
            dict.fromkeys(
                str(item)
                for item in free_initial_boundary_visit_capped_leaf_ids or []
                if str(item)
            )
        )
        if visit_capped_leaf_ids:
            lines.append(
                "  - Retired after exhausting the exploration budget of "
                f"{free_initial_boundary_max_modifications_per_leaf} validated "
                "modifications: "
                + ", ".join(f"`{leaf_id}`" for leaf_id in visit_capped_leaf_ids)
                + "."
            )
        visit_counts = free_initial_boundary_visit_counts or {}
        if visit_counts:
            lines.append(
                "- Prior actual modification counts: "
                + ", ".join(
                    f"`{leaf_id}`={int(count)}"
                    for leaf_id, count in sorted(visit_counts.items())
                )
                + "."
            )
        read_only_paths = sorted(
            {
                str(item).strip()
                for item in free_initial_boundary_read_only_paths or []
                if str(item).strip()
            }
        )
        if read_only_paths:
            lines.append(
                "- The selection controller has made these existing Harness "
                "files read-only for this update: "
                + ", ".join(f"`workspace/{path}`" for path in read_only_paths)
                + ". You may inspect them, but do not edit, delete, rename, "
                "recreate, chmod, or overwrite them. Choose another Harness "
                "component; rejected writes do not end this update."
            )

    if k > 1:
        trial_stats = stats.get("trial_stats", {})
        pass_at_k_data = stats.get("pass_at_k", {})
        pass_at_rates = pass_at_k_data.get("pass_at", {})
        lines.append(f"- **Evaluation**: each task runs {k} times")
        lines.append(f"- Pass rate: **{stats['pass_rate']:.1%}**")
        if pass_at_rates:
            pak_str = " | ".join(f"pass@{i}={pass_at_rates[i]:.1%}" for i in sorted(pass_at_rates))
            lines.append(f"- **Pass@k**: {pak_str}")
        lines.append(f"- Tasks: {stats['n_pass']} all-pass | {stats['n_fail']} has-failure | {stats['n_exception']} exception")
        if trial_stats:
            lines.append(f"- Per-trial stats: {trial_stats['n_pass']} pass, {trial_stats['n_fail']} fail, {trial_stats['n_exception']} exception out of {trial_stats['n_total']} trials (trial pass rate: {trial_stats['trial_pass_rate']:.1%})")
    else:
        lines.append(f"- Pass rate: **{stats['pass_rate']:.1%}** ({stats['n_pass']}/{stats['n_total']})")
        lines.append(f"- Pass: {stats['n_pass']} | Fail: {stats['n_fail']} | Exception: {stats['n_exception']}")

    if stats["exception_types"]:
        exc_str = ", ".join(f"{ek}: {ev}" for ek, ev in stats["exception_types"].items())
        lines.append(f"- Exception types: {exc_str}")
    n_timeout_tasks = len(stats.get("timeout_tasks", set()))
    n_pure_infra = len(stats.get("infrastructure_error_tasks", []))
    if n_timeout_tasks > 0:
        lines.append(f"- ⏱️ {n_timeout_tasks} tasks TIMED OUT (agent or verifier budget exhausted; counted as unsuccessful outcomes, traces available for analysis)")
    if n_pure_infra > 0:
        lines.append(f"- Warning: {n_pure_infra} tasks had infra errors (NOT agent capability issues)")
    lines.append("- Other exceptions are execution errors with unclassified causes; inspect traces for Harness bugs before attributing them to infrastructure.")

    if diff is not None:
        n_regressed = len(diff.get("regressed", []))
        n_stable_pass = len(diff.get("stable_pass", []))
        n_prev_pass_tested = n_stable_pass + n_regressed
        if n_prev_pass_tested > 0:
            retention_rate = n_stable_pass / n_prev_pass_tested
            lines.append(f"- Regressions: **{n_regressed}** (passed last iteration -> failed this iteration)")
            lines.append(f"- Retention rate: **{retention_rate:.1%}** ({n_stable_pass}/{n_prev_pass_tested} previously passed and still passing)")

    # -- 2. Task Classification Details --
    lines.append("\n## 2. Task Classification Details")
    task_results = stats["task_results"]
    per_task_rollouts = stats.get("per_task_rollouts", {})
    pass_tasks = sorted(t for t, r in task_results.items() if r == "pass")
    fail_tasks = sorted(t for t, r in task_results.items() if r == "fail")
    exc_tasks = sorted(t for t, r in task_results.items() if r == "exception")

    if k > 1:
        lines.append(f"\n### ✅ Passed ({len(pass_tasks)}) — all {k} rollouts passed")
    else:
        lines.append(f"\n### ✅ Passed ({len(pass_tasks)})")
    if pass_tasks:
        lines.append(", ".join(pass_tasks))

    if k > 1:
        per_task_pass_at = pass_at_k_data.get("per_task_pass_at", {}) if pass_at_k_data else {}
        lines.append(f"\n### ❌ Failed ({len(fail_tasks)}) - Primary optimization target")
        if fail_tasks and per_task_rollouts:
            partial_pass = []
            zero_pass = []
            for t in fail_tasks:
                ro = per_task_rollouts.get(t, {})
                tp = ro.get("n_pass", 0)
                if tp > 0:
                    partial_pass.append((t, tp, ro.get("total", k)))
                else:
                    zero_pass.append(t)
            if partial_pass:
                lines.append(f"\n#### Partial pass ({len(partial_pass)}) — high-priority targets")
                lines.append("**Action required**: For each partial-pass task, read BOTH a passing and a failing rollout's `nexau_in_memory_tracer.cleaned.json`, compare where they diverge, and identify why one succeeded and the other failed.")
                for t, tp, total in partial_pass:
                    task_pass_at = per_task_pass_at.get(t, {})
                    pak_str = ", ".join(f"pass@{i}={task_pass_at[i]:.0%}" for i in sorted(task_pass_at)) if task_pass_at else ""
                    lines.append(f"- {t}: {tp}/{total} passed ({pak_str})")
            if zero_pass:
                lines.append(f"\n#### Zero pass ({len(zero_pass)}) — failed all {k} rollouts")
                lines.append(", ".join(zero_pass))
        elif fail_tasks:
            lines.append(", ".join(fail_tasks))
    else:
        lines.append(f"\n### ❌ Failed ({len(fail_tasks)}) - Primary optimization target")
        if fail_tasks:
            lines.append(", ".join(fail_tasks))

    timeout_tasks_set = stats.get("timeout_tasks", set())
    timeout_exc_tasks = sorted(t for t in exc_tasks if t in timeout_tasks_set)
    pure_exc_tasks = sorted(t for t in exc_tasks if t not in timeout_tasks_set)

    if timeout_exc_tasks:
        lines.append(f"\n### ⏱️ Timed Out ({len(timeout_exc_tasks)}) - Agent exceeded time limit, analyze traces")
        lines.append("These tasks timed out (agent ran out of time). Their traces show what the agent did before being terminated.")
        lines.append("Analyze these traces to understand why the agent was too slow and how to improve efficiency.")
        lines.append(", ".join(timeout_exc_tasks))

    if pure_exc_tasks:
        lines.append(f"\n### ⚠️ Infrastructure Exceptions ({len(pure_exc_tasks)}, not agent issues, please ignore)")
        exc_by_type: dict[str, list[str]] = {}
        for tn in pure_exc_tasks:
            et = "Unknown"
            try:
                td = _find_trial_dir(job_dir, tn)
                if td:
                    ep = td / "exception.txt"
                    if ep.exists():
                        et = _extract_exception_type(ep.read_text(errors="replace"))
            except OSError:
                pass
            exc_by_type.setdefault(et, []).append(tn)
        for et, tasks in exc_by_type.items():
            lines.append(f"- {et} ({len(tasks)}): {', '.join(tasks[:10])}")

    # -- 3. Cross-Iteration Change Matrix --
    if diff is not None:
        rollout_details = diff.get("rollout_details", {})
        lines.append(f"\n## 3. Detailed Cross-Iteration Analysis (iteration {iteration-1} -> {iteration})")

        if k > 1 and rollout_details:
            def _eq_fmt(t):
                if t in rollout_details:
                    pn, cn, tot = rollout_details[t]
                    return f"{t} ({pn}/{tot}->{cn}/{tot})"
                return t
            def _eq_fmt_list(tasks):
                return ", ".join(_eq_fmt(t) for t in tasks)

            if diff["flipped"]:
                lines.append(f"\n### 🎉 Improved fail->all-pass ({len(diff['flipped'])}) - Your changes worked on these tasks")
                lines.append(_eq_fmt_list(diff["flipped"]))
            if diff["regressed"]:
                lines.append(f"\n### 🔴 Regressed all-pass->fail ({len(diff['regressed'])}) - Must be addressed first")
                lines.append(_eq_fmt_list(diff["regressed"]))
            if diff.get("rollout_improved"):
                lines.append(f"\n### 📈 Rollout improved, still not all-pass ({len(diff['rollout_improved'])}) - Partial improvement")
                lines.append(_eq_fmt_list(diff["rollout_improved"]))
            if diff.get("rollout_regressed"):
                lines.append(f"\n### 📉 Rollout regressed, still not all-pass ({len(diff['rollout_regressed'])}) - Partial regression")
                lines.append(_eq_fmt_list(diff["rollout_regressed"]))
            if diff.get("rollout_unchanged"):
                lines.append(f"\n### 📌 Stable fail, same rollout results ({len(diff['rollout_unchanged'])}) - Needs new strategy")
                lines.append(_eq_fmt_list(diff["rollout_unchanged"]))
            if diff.get("stable_pass"):
                lines.append(f"\n### 🛡️ Stable all-pass ({len(diff['stable_pass'])}) - Protect, avoid breaking")
                lines.append(", ".join(diff["stable_pass"]))
            if diff.get("exception_to_fail"):
                lines.append(f"\n### 🆕 New optimization targets exception->fail ({len(diff['exception_to_fail'])}) - Previously blocked by infra errors, now optimizable")
                lines.append(_eq_fmt_list(diff["exception_to_fail"]))
            if diff.get("infra_recovered"):
                lines.append(f"\n### Infra recovered exception->pass ({len(diff['infra_recovered'])}, for reference only)")
            if diff.get("infra_lost"):
                lines.append(f"\n### Infra failure pass->exception ({len(diff['infra_lost'])}, for reference only)")
            if diff.get("fail_to_exception"):
                lines.append(f"\n### fail->exception ({len(diff['fail_to_exception'])}, for reference only)")
        else:
            if diff["flipped"]:
                lines.append(f"\n### 🎉 Improved fail->pass ({len(diff['flipped'])}) - Your changes worked on these tasks")
                lines.append(", ".join(diff["flipped"]))
            if diff["regressed"]:
                lines.append(f"\n### 🔴 Regressed pass->fail ({len(diff['regressed'])}) - Must be addressed first")
                lines.append(", ".join(diff["regressed"]))
            if diff.get("stable_fail"):
                lines.append(f"\n### 📌 Stable fail fail->fail ({len(diff['stable_fail'])}) - Needs new strategy")
                lines.append(", ".join(diff["stable_fail"]))
            if diff.get("stable_pass"):
                lines.append(f"\n### 🛡️ Stable pass pass->pass ({len(diff['stable_pass'])}) - Protect, avoid breaking")
                lines.append(", ".join(diff["stable_pass"]))
            if diff.get("exception_to_fail"):
                lines.append(f"\n### 🆕 New optimization targets exception->fail ({len(diff['exception_to_fail'])}) - Previously blocked by infra errors, now optimizable")
                lines.append(", ".join(diff["exception_to_fail"]))
            if diff.get("infra_recovered"):
                lines.append(f"\n### Infra recovered exception->pass ({len(diff['infra_recovered'])}, for reference only)")
            if diff.get("infra_lost"):
                lines.append(f"\n### Infra failure pass->exception ({len(diff['infra_lost'])}, for reference only)")
            if diff.get("fail_to_exception"):
                lines.append(f"\n### fail->exception ({len(diff['fail_to_exception'])}, for reference only)")

        lines.append(f"\n- Net change: {diff['net']:+d}")
        if prev_stats:
            prev_rate = prev_stats.get("pass_rate", 0)
            cur_rate = stats["pass_rate"]
            delta = cur_rate - prev_rate
            lines.append(f"- Pass rate change: {prev_rate:.1%} -> {cur_rate:.1%} ({delta:+.1%})")
        if diff["net"] < 0:
            lines.append("- ⚠️ **Net regression**: Previous iteration changes may be harmful")

    # -- 4. Raw batch evidence --
    if batch_trajectory_path:
        lines.append("\n## 4. Raw Batch Trajectory Environment")
        lines.append(f"- Complete batch environment: `{batch_trajectory_path}/`")
        lines.append(
            "- `manifest.json` describes coverage; `trajectories.jsonl` contains "
            "one complete rollout record per line, including the full available tracer, "
            "episode, verifier output, reward, and exception."
        )
        lines.append(
            "- Use the dedicated read-only trajectory tools to browse the deterministic "
            "`catalog.json` and `views.jsonl` indexes. Do not load the entire raw JSONL "
            "into context unless a tool view is insufficient."
        )
        lines.append(
            "- No debugger, Failure Card, or controller-authored root cause was "
            "generated. Inspect the raw records and form your own hypothesis."
        )

    # -- 5. Historical Trends --
    if scores_trend and len(scores_trend) >= 2:
        if k > 1:
            lines.append("\n## 5. Historical Trends")
            for i in range(1, k + 1):
                pak_parts = []
                for s in scores_trend:
                    s_pass_at = s.get("pass_at", {})
                    val = s_pass_at.get(i, s_pass_at.get(str(i)))
                    if val is not None:
                        pak_parts.append(f"iter{s['iteration']}: {val:.1%}")
                if pak_parts:
                    lines.append(f"- pass@{i}: {' -> '.join(pak_parts)}")
        else:
            lines.append("\n## 5. Historical Trends (Pass Rate)")
            trend_parts = []
            for s in scores_trend:
                rate = s.get("pass_rate", 0)
                trend_parts.append(f"iter{s['iteration']}: {rate:.1%}")
            lines.append(f"- {' -> '.join(trend_parts)}")

    # -- 6. Best Ever --
    if best_ever:
        lines.append("\n## 6. Best Ever")
        lines.append(f"- Best pass rate: **{best_ever.get('pass_rate', best_ever.get('capability_rate', 0)):.1%}** (iteration {best_ever['iteration']})")
        if best_ever["iteration"] != iteration:
            lines.append(f"- Best version snapshot: `runs/iteration_{best_ever['iteration']:03d}/input/workspace/`")

    # -- 7. Task Stability --
    if stability:
        lines.append("\n## 7. Task Stability Analysis (Across All Historical Iterations)")
        if stability["unstable"]:
            lines.append(f"- Variable-outcome tasks ({len(stability['unstable'])}; inspect reusable failure mechanisms, avoid instance-specific fixes): {stability['unstable'][:20]}")
        if stability.get("possibly_unstable"):
            lines.append(f"- Possibly unstable ({len(stability['possibly_unstable'])}): {stability['possibly_unstable'][:15]}")
        lines.append(f"- Stable pass: {len(stability['stable_pass'])}")
        lines.append(f"- Stable fail: {len(stability['stable_fail'])} - These are the primary optimization targets")
        if stability["infra_only"]:
            lines.append(f"- Exception-only tasks: {len(stability['infra_only'])}; inspect traces to distinguish Harness defects from infrastructure failures.")

    if evolution_control and evolution_control.get("enabled", False):
        stability_control = evolution_control.get("stability", {}) or {}
        lines.append("\n## 9. Atomic Harness Evolution Boundary")
        lines.append(
            f"- Atomic leaf inventory: `runs/iteration_{iteration:03d}/input/atomic_leaves.json`"
        )
        lines.append(
            "- Choose complete, testable improvements from raw batch trajectories. "
            "Use the subset of B_t needed for the implementation and its dependencies."
        )
        max_leaf_changes = stability_control.get("max_leaf_changes", 3)
        leaf_limit = (
            "any necessary subset of B_t"
            if max_leaf_changes is None
            else f"at most {max_leaf_changes} target leaves"
        )
        hypothesis_limit = stability_control.get("max_independent_hypotheses", 1)
        lines.append(f"- Candidate scope: {leaf_limit}; " + (
            "no additional hypothesis-count limit." if hypothesis_limit is None
            else f"at most {hypothesis_limit} independent change objective(s)."
        ))
        if (
            stability_control.get("acceptance_mode") == "cumulative"
            and (modification_boundary or {}).get("phase") != "boundary_selection"
        ):
            lines.append(
                "- Cumulative evolution: runnable, boundary-valid edits are retained, "
                "including ties and performance declines, so the next iteration can "
                "repair or extend them. Only invalid edits or execution outages roll "
                "back immediately. Paired delta updates boundary evidence independently."
            )
        lines.append(
            "- The controller generates the manifest from the actual semantic diff; "
            "do not create change_manifest.json yourself."
        )

    if modification_boundary:
        lines.append("\n## 9b. Enforced Dynamic Modification Boundary B_t")
        boundary_phase = modification_boundary.get("phase", "harness_evolution")
        boundary_frozen = bool(modification_boundary.get("boundary_frozen", False))
        if boundary_phase == "boundary_selection":
            coverage = modification_boundary.get("exploration_coverage", {}) or {}
            probe_task_count = int(
                modification_boundary.get("selection_probe_task_count", 0) or 0
            )
            lines.append(
                "- Phase 1/2: exhaustive initial-boundary selection. Candidate "
                "outcomes are evidence for selecting the model-specific B0."
            )
            if probe_task_count:
                lines.append(
                    f"- This is a {probe_task_count}-task micro-probe for rough "
                    "boundary evidence, not a formal performance estimate."
                )
            lines.append(
                "- This is an isolated B0 probe. After paired validation, the "
                "Harness restores the same immutable initial H0. No probe code "
                "change is inherited by another probe or formal evolution; only "
                "leaf-level outcome evidence is retained."
            )
            lines.append(
                "- Coverage objective: prioritize real tests of previously unseen "
                f"atomic leaves. Exposed {coverage.get('exposed_count', 0)}/"
                f"{coverage.get('universe_count', 0)}; tested "
                f"{coverage.get('tested_count', 0)}/"
                f"{coverage.get('universe_count', 0)}. Exposure alone does not "
                "count as exploration."
            )
            frontier = modification_boundary.get(
                "exploration_frontier_leaf_ids", []
            ) or []
            if frontier:
                lines.append(
                    "- Required exploration frontier for this candidate: "
                    + ", ".join(f"`{leaf_id}`" for leaf_id in frontier)
                    + ". Make a real, coherent attempt on at least "
                    "one of these untested editable leaves. Previously tested "
                    "leaves must not displace this frontier."
                )
            active_probe_unit = (
                modification_boundary.get("active_probe_unit", {}) or {}
            )
            if active_probe_unit.get("require_all_members"):
                member_ids = active_probe_unit.get("member_leaf_ids", []) or []
                lines.append(
                    "- The active creation probe is one dependency-closed unit: "
                    "the candidate must change every member coherently in the same "
                    "candidate, or it will be rolled back as incomplete: "
                    + ", ".join(f"`{leaf_id}`" for leaf_id in member_ids)
                    + "."
                )
        elif boundary_frozen:
            lines.append(
                "- Formal harness evolution inside the locked B0. "
                "This boundary will not expand or contract."
            )
        lines.append(
            "- This is a write-permission boundary, not merely a suggestion. "
            "Only the active and probationary leaf IDs below may be modified."
        )
        lines.append(
            f"- Editable: {modification_boundary.get('editable_count', 0)} leaves; "
            f"read-only/frozen: {modification_boundary.get('frozen_count', 0)} leaves."
        )
        active_leaves = modification_boundary.get("active", []) or []
        probationary_leaves = modification_boundary.get("probationary", []) or []
        lines.append("- Active editable leaves:")
        if active_leaves:
            for leaf in active_leaves:
                outcomes = leaf.get("candidate_outcomes", {}) or {}
                lines.append(
                    f"  - `{leaf['leaf_id']}` — `{leaf['path']}`; "
                    f"{leaf.get('preview', '')[:140]} "
                    f"[candidate outcomes: {outcomes.get('successful', 0)} "
                    f"positive, {outcomes.get('failed', 0)} negative; "
                    f"validated score: {leaf.get('validated_outcome_score', 0)}; "
                    f"inactivity penalty: {leaf.get('inactivity_penalty', 0)}; "
                    f"inactive updates: {leaf.get('inactivity_updates', 0)}]"
                )
        else:
            lines.append("  - (none)")
        lines.append("- Probationary editable leaves:")
        if probationary_leaves:
            for leaf in probationary_leaves:
                outcomes = leaf.get("candidate_outcomes", {}) or {}
                lines.append(
                    f"  - `{leaf['leaf_id']}` — `{leaf['path']}`; "
                    f"{leaf.get('preview', '')[:140]} "
                    f"[candidate outcomes: {outcomes.get('successful', 0)} "
                    f"positive, {outcomes.get('failed', 0)} negative; "
                    f"validated score: {leaf.get('validated_outcome_score', 0)}; "
                    f"inactivity penalty: {leaf.get('inactivity_penalty', 0)}]"
                )
        else:
            lines.append("  - (none)")
        lines.append(
            "- Every other leaf in `atomic_leaves.json` and episodic "
            "ShortTermMemory state are read-only. A new asset is writable only "
            "when its matching `create:<component>` atom is editable. Any other "
            "write is quarantined and rolled back before evaluation."
        )
        lines.append(
            "- Leaf boundary markers (`che-leaf:` and `/che-leaf`) are frozen "
            "delimiters. Never move, remove, reindent, or append them to content; "
            "edit only the body between the marker lines."
        )
        lines.append(
            "- For a precise existing-leaf edit, use `edit_atomic_leaf` with its "
            "exact leaf ID and replacement body. For a coherent multi-leaf or "
            "create-atom change, normal file tools are available."
        )
        if boundary_phase == "boundary_selection":
            lines.append(
                "- Frozen atoms are queued for later isolated probes. Do not edit "
                "them now; the controller advances the frontier only after a real "
                "candidate outcome."
            )
        elif boundary_frozen:
            lines.append(
                "- If the best implementation needs a frozen atom, do not edit it: "
                "initial-boundary selection has ended and B0 is immutable. Choose the "
                "best coherent improvement available inside B0."
            )
        else:
            lines.append(
                "- If the best implementation needs a frozen atom, do not edit it. "
                "The Harness runs a separate read-only boundary review after this "
                "candidate is checked; that review can expand B_t for the next round."
            )
        lines.append(
            "- A no-edit result is valid. Do not force an unrelated edit merely "
            "because the trace implicates a frozen leaf."
        )
        lines.append(
            "- Candidate outcome counters below are boundary evidence: repeated "
            "negative paired outcomes are noisy change-set evidence shared by touched "
            "leaves, not isolated causal proof. Investigate failures and interactions; "
            "a prior soft decline does not prohibit repairing an editable leaf. "
            "Inactivity alone does not show that a component is ineffective."
        )
        if modification_boundary.get("contraction_window") is not None:
            lines.append(
                "- Performance contraction uses the latest "
                f"{modification_boundary['contraction_window']} distinct leaf edits "
                "involving each leaf, requiring at least "
                f"{modification_boundary['contraction_min_failures']} negative trials "
                f"AND a net score < {modification_boundary['contract_score_threshold']}. "
                "Ties are not failures; the same leaf edit refreshes one vote. "
                "See contraction_evidence in modification_boundary.json for the "
                "actual window; lifetime outcome counters are historical context."
            )
            if modification_boundary.get("max_probation_updates") is None:
                lines.append(
                    "- Newly admitted leaves do not expire just because stream "
                    "iterations pass. They remain editable until sufficient "
                    "negative evidence or a Harness execution failure."
                )
        lines.append(
            f"- Boundary clock: {modification_boundary.get('stream_batches_seen', 0)} "
            "stream batches observed, "
            f"{modification_boundary.get('boundary_updates', 0)} updates completed; "
            "next update in "
            f"{modification_boundary.get('next_boundary_update_in_stream_batches', 0)} "
            "stream batch(es)."
        )
        if boundary_phase == "harness_evolution" and not boundary_frozen:
            lines.append(
                "- After validation, the boundary agent may incrementally admit up "
                f"to {modification_boundary.get('max_expand_per_update', 2)} frozen "
                "atoms into probationary B_t. It may also choose an empty set."
            )

    if controller_state:
        lines.append("\n## 10. Controller State (Authoritative)")
        champion_iteration = controller_state.get("champion_iteration")
        active_candidate = controller_state.get("active_candidate_id")
        lines.append(f"- Champion iteration: {champion_iteration}")
        lines.append(f"- Active Candidate: {active_candidate or 'none'}")
        if active_candidate:
            candidate = (controller_state.get("candidates", {}) or {}).get(
                active_candidate, {}
            )
            lines.append(f"- Candidate status: {candidate.get('status', 'unknown')}")
        else:
            lines.append("- Current workspace is the controller's retained working harness; consult its latest candidate outcome before claiming improvement.")
        rolled_back = [
            candidate_id
            for candidate_id, candidate in (
                controller_state.get("candidates", {}) or {}
            ).items()
            if candidate.get("status") == "rolled_back"
        ]
        if rolled_back:
            lines.append(
                "- Rolled-back Candidates are not active: "
                f"{', '.join(sorted(rolled_back)[-5:])}"
            )

    # -- Execution Instructions --
    lines.append("\n## Execution Instructions")
    lines.append(
        "Analyze failures → verify evidence → implement complete improvements "
        "inside B_t → validate their interactions. The controller owns commits and the manifest."
    )
    if k > 1:
        lines.append(f"**Important**: This experiment uses {k} rollouts per task. The fundamental goal is to **maximize pass@1** — the single-attempt success rate.")
        lines.append("**Important**: 'Partial pass' tasks are your highest-leverage targets. Compare passing vs failing rollouts of the same task to find why one succeeded and the other failed, then make the successful strategy the reliable default. This is the fastest path to higher pass@1.")
    else:
        lines.append("**Important**: Use pass rate as the optimization target. Timed-out tasks should be analyzed — understand why the agent ran out of time.")
    if batch_trajectory_path:
        lines.append(
            "**Important**: Use the batch trajectory environment as the single "
            "evidence source. Inspect complete passing and failing records before editing."
        )
    if stability and stability.get("unstable"):
        lines.append("**Important**: Variable-outcome tasks remain valid sources of reusable failure mechanisms. Compare their passing and failing traces; avoid instance-specific fixes.")

    return "\n".join(lines)


def build_boundary_review_outcome(
    *,
    registration,
    validation_outcome: dict | None,
    snapshot_dir: Path,
    workspace_dir: Path,
    evolution_abort_reason: str | None = None,
) -> dict:
    """Summarize the authoritative post-write state for boundary review.

    The evolve report describes what the model attempted.  It is not a source
    of truth for whether the controller admitted, validated, promoted, or
    rolled back that attempt.  Keep this payload compact so the read-only
    boundary agent receives the actual outcome without embedding trajectories
    or other large evaluation artifacts a second time.
    """

    before = snapshot_workspace(snapshot_dir)
    after = snapshot_workspace(workspace_dir)
    post_check_changed_paths = sorted(
        path
        for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    )

    candidate = None
    if registration is not None:
        candidate = {
            "candidate_id": registration.candidate_id,
            "status": registration.status,
            "restored": bool(registration.restored),
            "attempted_leaf_ids": list(registration.leaf_ids),
            "rejection_or_quarantine_reason": registration.reason,
        }

    validation = None
    if validation_outcome is not None:
        baseline = validation_outcome.get("baseline_stats", {}) or {}
        challenger = validation_outcome.get("validation_stats", {}) or {}

        def compact_stats(stats: dict) -> dict:
            return {
                key: stats.get(key)
                for key in (
                    "pass_rate",
                    "n_pass",
                    "n_fail",
                    "n_exception",
                    "n_total",
                )
                if stats.get(key) is not None
            }

        validation = {
            "action": validation_outcome.get("action"),
            "reason": validation_outcome.get("reason"),
            "baseline": compact_stats(baseline),
            "challenger": compact_stats(challenger),
            "pass_rate_delta": (
                float(challenger.get("pass_rate", 0.0))
                - float(baseline.get("pass_rate", 0.0))
            ),
        }

    if evolution_abort_reason is not None:
        workspace_state = "restored_champion_after_incomplete_evolution"
    elif registration is not None and registration.restored:
        workspace_state = "restored_champion_after_quarantine"
    elif validation is not None and validation.get("action") == "rollback":
        workspace_state = "restored_champion_after_validation"
    elif validation is not None and validation.get("action") == "promote":
        workspace_state = "promoted_candidate"
    elif validation is not None and validation.get("action") == "retain":
        workspace_state = "retained_candidate_for_cumulative_evolution"
    elif registration is not None and registration.candidate_id:
        workspace_state = "challenger_retained_pending_future_observation"
    elif post_check_changed_paths:
        workspace_state = "workspace_changed_without_registered_candidate"
    else:
        workspace_state = "champion_unchanged"

    return {
        "current_workspace_state": workspace_state,
        "evolution_attempt": {
            "completed": evolution_abort_reason is None,
            "abort_reason": evolution_abort_reason,
        },
        "candidate": candidate,
        "paired_validation": validation,
        "post_check_changed_paths": post_check_changed_paths,
    }


def build_boundary_expansion_query(
    *,
    evolve_result: str,
    max_leaves: int,
    controller_outcome: dict | None = None,
    boundary_context: dict | None = None,
) -> str:
    """Build a compact, standalone incremental decision for next iteration's B_t.

    The original evolution prompt already embeds trajectories and historical
    context.  Repeating it here can exhaust the boundary agent's context before
    it reaches the authoritative controller outcome, so this review receives
    only the evolve summary, post-write outcome, and current boundary state.
    """
    outcome_payload = json.dumps(
        controller_outcome or {"current_workspace_state": "unknown"},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    boundary_payload = json.dumps(
        boundary_context or {"status": "unavailable"},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    return f"""## Post-evolution incremental boundary review

This is a read-only controller review, not a second evolution pass. If more
detail is needed, inspect the batch trajectory environment provided in
`EVOLVE_BATCH_ENVIRONMENT`; do not ask for the original evolution prompt.
The authoritative boundary state below embeds the complete active,
probationary, and currently eligible frozen leaf inventory. Frozen leaves still
in cooldown are summarized by count and intentionally have no selectable IDs.
Do not search the filesystem for a second copy of that inventory.

The evolve attempt returned:

```text
{evolve_result[:8000]}
```

The controller then enforced the boundary and paired validation. This outcome
is authoritative about the workspace that actually survived:

```json
{outcome_payload}
```

The controller has also applied leaf scores and deterministic contraction. The
current accumulated boundary below is authoritative:

```json
{boundary_payload}
```

Do not describe attempted changes as applied when the controller restored the
Champion or when `post_check_changed_paths` is empty.

Do not modify the workspace and do not replace or reselect B_t. Decide only the
incremental expansion ΔB+ for the next iteration. Existing active or
probationary leaves remain accumulated and must not be submitted again. Select
the dependencies needed to test the supported improvement hypotheses. Repeated
failure of an active prompt rule can justify a runtime mechanism in a frozen
component; a new component cannot have positive paired evidence before its
first admission. A
`create:<component>` atom is a normal operation type; when a new capability also
requires registration or description changes, select the complete coherent set.
The only valid tool in this review is `submit_boundary_expansion`; do not call
`edit_atomic_leaf`, `write_file`, or any general filesystem exploration tool.

Call `submit_boundary_expansion` exactly once with zero through {max_leaves}
IDs from the `frozen` list below; every listed ID is currently eligible. Active,
probationary, cooldown, unknown, and structural IDs are invalid. Select an empty
set when the current boundary is sufficient or the evidence is weak. There is
no target size to fill, and unrelated leaves must not be bundled together.
"""


EVOLVE_TRACER_FLUSH_INTERVAL_SEC = 60

_INCOMPLETE_EVOLVE_MARKERS = (
    ("prompt_too_long", "[Error: Prompt too long ("),
    ("insufficient_response_tokens", "[Error: Insufficient tokens for response ("),
    ("maximum_iterations", "[Error: Maximum iteration limit reached.]"),
    ("maximum_iterations", "[Note: Maximum iteration limit reached]"),
)


def incomplete_evolve_reason(result: str | None) -> str | None:
    """Return NexAU's force-stop reason when the final response is incomplete.

    NexAU currently exposes its stop reason to callers through a deterministic
    suffix in the returned response.  Limit detection to the tail so an evolve
    report that merely quotes an older trajectory error is not rejected.
    """

    tail = str(result or "").strip()[-2000:]
    for reason, marker in _INCOMPLETE_EVOLVE_MARKERS:
        if marker in tail:
            return reason
    return None


_evolve_tracer_states: dict[str, dict] = {}
_evolve_tracer_flush_locks: dict[str, threading.Lock] = {}
_evolve_tracer_registry_lock = threading.Lock()


def _register_tracer(key: str, agent, log_dir: Path) -> None:
    with _evolve_tracer_registry_lock:
        _evolve_tracer_states[key] = {"agent": agent, "log_dir": log_dir}
        _evolve_tracer_flush_locks.setdefault(key, threading.Lock())


def _unregister_tracer(key: str) -> None:
    with _evolve_tracer_registry_lock:
        _evolve_tracer_states.pop(key, None)
        _evolve_tracer_flush_locks.pop(key, None)


def _dump_evolve_tracer_to_disk(tracer_key: str = "default") -> None:
    """Write current InMemoryTracer snapshot to disk in cleaned format (atomic via tmp+rename)."""
    from nexau.archs.tracer.adapters.in_memory import InMemoryTracer
    from trace_converter import extract_trace_data_from_inmemory_dump

    state = _evolve_tracer_states.get(tracer_key)
    if state is None:
        return
    agent = state.get("agent")
    log_dir = state.get("log_dir")
    if agent is None or log_dir is None:
        return
    lock = _evolve_tracer_flush_locks.get(tracer_key)
    if lock is None or not lock.acquire(blocking=False):
        return
    try:
        for tracer in agent.config.tracers:
            if isinstance(tracer, InMemoryTracer):
                raw_spans = tracer.dump_traces()
                cleaned = extract_trace_data_from_inmemory_dump(
                    raw_spans,
                    include_system_prompt_message=True,
                    include_user_message=True,
                    capture_errors=True,
                    jsonable_output=True,
                )
                path = os.path.join(str(log_dir), "nexau_in_memory_tracer.cleaned.json")
                tmp_path = path + ".tmp"
                with open(tmp_path, "w") as f:
                    json.dump(cleaned, f, indent=2, ensure_ascii=False)
                os.replace(tmp_path, path)
                break
    except Exception as e:
        sys.stderr.write(f"[evolve-trace] failed to flush tracer: {e}\n")
    finally:
        lock.release()


def _periodic_evolve_tracer_flush(stop_event: threading.Event, tracer_key: str = "default") -> None:
    """Background thread: flush evolve agent tracer to disk periodically."""
    while not stop_event.wait(EVOLVE_TRACER_FLUSH_INTERVAL_SEC):
        _dump_evolve_tracer_to_disk(tracer_key)


def save_evolve_trace(agent, log_dir: Path, iteration: int,
                      tracer_key: str = "default") -> None:
    """Save the evolve agent's full conversation history and cleaned tracer to the log directory."""
    log_dir.mkdir(parents=True, exist_ok=True)
    trace_path = log_dir / "evolve_trace.json"
    try:
        trace = getattr(agent, "full_trace", None) or list(agent.history)
        messages = []
        for msg in trace:
            try:
                messages.append(msg.model_dump(mode="json"))
            except Exception:
                messages.append({"role": str(getattr(msg, "role", "unknown")),
                                 "content": str(getattr(msg, "content", ""))})
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=2, default=str)
        print(f"[trace] Saved evolve agent trace ({len(messages)} messages) -> {trace_path.name}")
    except Exception as e:
        print(f"[trace] Failed to save trace: {e}")

    _dump_evolve_tracer_to_disk(tracer_key)


def install_nexau_openai_tool_call_compat() -> None:
    """Normalize OpenAI SDK tool-call models before NexAU parses them.

    Some OpenAI-compatible endpoints return Pydantic
    ``ChatCompletionMessageFunctionToolCall`` instances.  NexAU v0.3.9 keeps
    the raw object when its first parsing attempt fails; the fallback is then
    passed to ``json.dumps`` and aborts the evolve run.  Converting the SDK
    object with its own serializer preserves the same tool-call payload while
    keeping NexAU's history JSON-safe.
    """
    from nexau.archs.main_sub.execution.model_response import ModelToolCall

    if getattr(ModelToolCall, "_che_openai_tool_call_compat", False):
        return

    original = ModelToolCall.from_openai.__func__

    @classmethod
    def from_openai_json_safe(cls, call):
        if not isinstance(call, dict):
            model_dump = getattr(call, "model_dump", None)
            if callable(model_dump):
                try:
                    call = model_dump(mode="json", warnings=False)
                except TypeError:
                    call = model_dump(mode="json")
        return original(cls, call)

    ModelToolCall.from_openai = from_openai_json_safe
    ModelToolCall._che_openai_tool_call_compat = True


def run_evolve_agent(config: dict, exp_dir: Path, iteration: int,
                     query: str,
                     job_dir: Path, iteration_dir: Path,
                     *, phase: str = "evolution") -> str:
    """Invoke NexAU evolve agent to analyze and improve workspace."""
    evolve_config_name = (
        "evolve_boundary_agent.yaml" if phase == "boundary" else "evolve_agent.yaml"
    )
    evolve_config_path = (exp_dir / "evolve_agent" / evolve_config_name).resolve()
    evolve_agent_dir = str((exp_dir / "evolve_agent").resolve())

    os.environ["EVOLVE_WORK_DIR"] = str(exp_dir)
    os.environ["EVOLVE_WORKSPACE_DIR"] = str((exp_dir / "workspace").resolve())
    os.environ["EVOLVE_ITERATION_INPUT"] = str((iteration_dir / "input").resolve())
    os.environ["EVOLVE_BATCH_ENVIRONMENT"] = str(
        (iteration_dir / "input" / "batch_trajectory").resolve()
    )
    os.environ.pop("EVOLVE_SELECTED_LEAF_ID", None)
    for variable in (
        "EVOLVE_FREE_SELECTION_BLOCKED_LEAF_IDS",
        "EVOLVE_FREE_SELECTION_SCHEMA_ROOT",
        "EVOLVE_FREE_SELECTION_GUARD_LOG",
        "EVOLVE_FREE_SELECTION_WORKSPACE_ONLY",
    ):
        os.environ.pop(variable, None)
    free_selection_worker = config.get("_free_initial_boundary_worker", {}) or {}
    if phase == "evolution" and isinstance(free_selection_worker, dict):
        if free_selection_worker:
            os.environ["EVOLVE_FREE_SELECTION_WORKSPACE_ONLY"] = "1"
        blocked_leaf_ids = sorted(
            {
                str(item)
                for item in free_selection_worker.get("blocked_leaf_ids", []) or []
            }
        )
        if blocked_leaf_ids:
            os.environ["EVOLVE_FREE_SELECTION_BLOCKED_LEAF_IDS"] = json.dumps(
                blocked_leaf_ids,
                ensure_ascii=False,
            )
            os.environ["EVOLVE_FREE_SELECTION_SCHEMA_ROOT"] = str(
                (iteration_dir / "input" / "workspace").resolve()
            )
            os.environ["EVOLVE_FREE_SELECTION_GUARD_LOG"] = str(
                (iteration_dir / "evolve" / "retired_leaf_guard.jsonl").resolve()
            )

    if evolve_agent_dir not in sys.path:
        sys.path.insert(0, evolve_agent_dir)

    evolve_llm = get_llm_config(config, role="evolve")
    print(
        f"[evolve] Starting evolve agent ({phase}, iteration {iteration}, model={evolve_llm['model']}, "
        f"job_dir={job_dir.name})...",
        flush=True,
    )
    set_llm_env(evolve_llm)

    install_nexau_openai_tool_call_compat()
    from nexau import Agent

    agent = Agent.from_yaml(config_path=evolve_config_path)

    evolve_log_dir = iteration_dir / "evolve"
    if phase != "evolution":
        evolve_log_dir = evolve_log_dir / phase
    evolve_log_dir.mkdir(parents=True, exist_ok=True)

    tracer_key = f"default-{phase}"
    _register_tracer(tracer_key, agent, evolve_log_dir)

    flush_stop = threading.Event()
    flush_thread = threading.Thread(
        target=_periodic_evolve_tracer_flush, args=(flush_stop, tracer_key), daemon=True,
    )
    flush_thread.start()

    raw_result = None
    try:
        raw_result = agent.run(
            message=query,
            context={
                "date": datetime.now().strftime("%Y-%m-%d"),
                "username": "agentic-harness-engineering",
                "working_directory": str(exp_dir),
                "workspace_path": "workspace",
                "iteration": iteration,
                "evolution_mode": phase,
            },
        )
    finally:
        flush_stop.set()
        flush_thread.join(timeout=2)
        save_evolve_trace(agent, evolve_log_dir, iteration, tracer_key=tracer_key)
        _unregister_tracer(tracer_key)

    result = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    abort_reason = incomplete_evolve_reason(result)
    if abort_reason is None:
        print(f"[evolve] Evolve agent completed ({phase})", flush=True)
    else:
        print(
            f"[evolve] Evolve agent stopped incomplete ({phase}): {abort_reason}",
            flush=True,
        )
    return result or ""


# ---------------------------------------------------------------------------
# Phase 3.5: Git Commit Workspace Changes
# ---------------------------------------------------------------------------

def git_tag_and_commit(workspace_dir: Path, iteration: int, evolve_result: str) -> None:
    """Tag and commit changes in workspace."""
    subprocess.run(["git", "add", "-A"], cwd=workspace_dir, check=True, capture_output=True)

    diff_result = subprocess.run(
        ["git", "diff", "--cached", "--stat"],
        cwd=workspace_dir, capture_output=True, text=True,
    )

    if not diff_result.stdout.strip():
        print(f"[git] iteration {iteration}: no file changes")
        subprocess.run(
            ["git", "tag", "-f", f"iteration_{iteration}"],
            cwd=workspace_dir, check=True, capture_output=True,
        )
        return

    summary = evolve_result[:200].replace("\n", " ").strip() if evolve_result else "auto evolution"
    commit_msg = f"iteration_{iteration}: {summary}"

    subprocess.run(
        ["git", "commit", "-m", commit_msg],
        cwd=workspace_dir, check=True, capture_output=True,
    )
    subprocess.run(
        ["git", "tag", "-f", f"iteration_{iteration}"],
        cwd=workspace_dir, check=True, capture_output=True,
    )

    print(f"[git] iteration {iteration}: committed and tagged")
    print(f"[git] Changes: {diff_result.stdout.strip()}")


# ---------------------------------------------------------------------------
# Periodic full evaluation
# ---------------------------------------------------------------------------

def run_periodic_full_evaluation(
    *,
    config: dict,
    exp_dir: Path,
    agent_config_filename: str,
    iteration: int,
    schedule_iteration: int | None = None,
    policy: PeriodicFullEvaluationPolicy,
    task_scheduler: TaskBatchScheduler | None,
) -> dict | None:
    """Evaluate the configured checkpoint without touching training state."""
    schedule_iteration = iteration if schedule_iteration is None else schedule_iteration
    if not policy.due(schedule_iteration):
        return None
    state = load_periodic_evaluation_state(exp_dir, policy)
    existing = evaluation_for_trigger(state, iteration)
    if existing is not None:
        print(
            f"[periodic-full] iteration {iteration} already completed: "
            f"{existing.get('pass_rate', 0.0):.1%}"
        )
        return existing
    selection = select_smoothed_checkpoint(
        state=state,
        trigger_iteration=iteration,
        trigger_formal_iteration=schedule_iteration,
        policy=policy,
    )
    if selection is None:
        print(
            f"[periodic-full] iteration {iteration}: no confirmed Champion "
            "checkpoint is available"
        )
        return None

    evaluation_dir = (
        exp_dir / "periodic_full_evaluation" / f"iteration_{iteration:03d}"
    )
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    selection_path = evaluation_dir / "selection.json"
    selection_path.write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    checkpoint_dir = exp_dir / selection["checkpoint_path"]
    isolated_workspace = evaluation_dir / "workspace"
    result_path = evaluation_dir / "result.json"
    started = time.monotonic()
    try:
        if not checkpoint_dir.exists():
            raise RuntimeError(f"Selected Champion checkpoint is missing: {checkpoint_dir}")
        if workspace_fingerprint(checkpoint_dir) != selection["fingerprint"]:
            raise RuntimeError("Selected Champion checkpoint fingerprint changed")
        if isolated_workspace.exists():
            if workspace_fingerprint(isolated_workspace) != selection["fingerprint"]:
                raise RuntimeError(
                    "Periodic full-evaluation workspace conflicts with selection"
                )
        else:
            shutil.copytree(checkpoint_dir, isolated_workspace)

        full_config, task_ids = build_full_evaluation_config(
            config,
            manifest=task_scheduler.manifest if task_scheduler is not None else None,
            policy=policy,
        )
        benchmark_dir = evaluation_dir / "benchmark"
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[periodic-full] iteration {iteration}: selected checkpoint "
            f"{selection['selected_iteration']} ({policy.checkpoint_selection}), observed score "
            f"{selection['moving_average']:.1%}; evaluating "
            f"{len(task_ids) if task_ids is not None else 'configured full'} tasks",
            flush=True,
        )
        job_dir = run_configured_evaluation(
            full_config,
            project_dir=PROJECT_DIR,
            workspace_dir=isolated_workspace,
            agent_config_filename=agent_config_filename,
            jobs_dir=benchmark_dir,
            harbor_runner=run_harbor,
        )
        stats = compute_stats(job_dir, k=rollout_k(full_config))
        stats = augment_evaluation_stats(full_config, job_dir, stats)
        artifact = {
            "status": "completed",
            "purpose": "report_only",
            "trigger_iteration": iteration,
            "formal_iteration": schedule_iteration,
            "selected_iteration": selection["selected_iteration"],
            "checkpoint_selection": policy.checkpoint_selection,
            "checkpoint_path": selection["checkpoint_path"],
            "fingerprint": selection["fingerprint"],
            "moving_average": selection["moving_average"],
            "window_iterations": selection["window_iterations"],
            "full_task_ids": task_ids,
            "job_dir": str(job_dir.relative_to(exp_dir)),
            "duration_minutes": round((time.monotonic() - started) / 60, 2),
            "stats": stats,
        }
        state_record = {
            key: artifact[key]
            for key in (
                "status",
                "purpose",
                "trigger_iteration",
                "formal_iteration",
                "selected_iteration",
                "checkpoint_selection",
                "checkpoint_path",
                "fingerprint",
                "moving_average",
                "window_iterations",
                "job_dir",
                "duration_minutes",
            )
        }
        state_record.update(
            {
                "pass_rate": float(stats["pass_rate"]),
                "n_pass": int(stats["n_pass"]),
                "n_fail": int(stats["n_fail"]),
                "n_exception": int(stats["n_exception"]),
                "n_total": int(stats["n_total"]),
                "result_path": str(result_path.relative_to(exp_dir)),
            }
        )
        print(
            f"[periodic-full] completed: {stats['pass_rate']:.1%} "
            f"({stats['n_pass']}/{stats['n_total']}, "
            f"exceptions={stats['n_exception']})",
            flush=True,
        )
    except Exception as exc:
        artifact = {
            "status": "failed",
            "purpose": "report_only",
            "trigger_iteration": iteration,
            "formal_iteration": schedule_iteration,
            "selected_iteration": selection["selected_iteration"],
            "checkpoint_selection": policy.checkpoint_selection,
            "checkpoint_path": selection["checkpoint_path"],
            "fingerprint": selection["fingerprint"],
            "moving_average": selection["moving_average"],
            "window_iterations": selection["window_iterations"],
            "duration_minutes": round((time.monotonic() - started) / 60, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }
        state_record = dict(artifact)
        state_record["result_path"] = str(result_path.relative_to(exp_dir))
        print(
            f"[periodic-full] failed without changing training state: "
            f"{artifact['error']}",
            flush=True,
        )
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(result_path)
    record_periodic_evaluation(exp_dir, policy, state_record)
    return state_record


def checkpoint_and_run_periodic_full_evaluation(
    *,
    config: dict,
    exp_dir: Path,
    workspace_dir: Path,
    agent_config_filename: str,
    iteration: int,
    pass_rate: float,
    evaluation_role: str | None,
    policy: PeriodicFullEvaluationPolicy,
    atomic_runtime: AtomicEvolutionRuntime,
    task_scheduler: TaskBatchScheduler | None,
) -> dict | None:
    """Record an eligible Champion, then run a due read-only full evaluation."""
    if not policy.enabled:
        return None
    if atomic_runtime.dynamic_boundary.enabled:
        formal_iteration = atomic_runtime.dynamic_boundary.formal_iteration_for(
            iteration
        )
        if formal_iteration <= 0:
            print(
                f"[checkpoint] iteration {iteration} is an initial-boundary "
                "selection probe; excluded from Champion selection and periodic "
                "full evaluation"
            )
            return None
    else:
        formal_iteration = iteration
    if atomic_runtime.controller.state.active_candidate_id is None:
        checkpoint = record_champion_checkpoint(
            exp_dir=exp_dir,
            workspace_dir=workspace_dir,
            iteration=iteration,
            formal_iteration=formal_iteration,
            pass_rate=pass_rate,
            evaluation_role=evaluation_role,
            champion_iteration=atomic_runtime.controller.state.champion_iteration,
            policy=policy,
        )
        print(
            f"[checkpoint] recorded working harness iteration {iteration}: "
            f"{checkpoint['fingerprint'][:12]}"
        )
    else:
        print(
            f"[checkpoint] iteration {iteration} ends with an unconfirmed "
            "Challenger; not eligible for model selection"
        )
    return run_periodic_full_evaluation(
        config=config,
        exp_dir=exp_dir,
        agent_config_filename=agent_config_filename,
        iteration=iteration,
        schedule_iteration=formal_iteration,
        policy=policy,
        task_scheduler=task_scheduler,
    )


# ---------------------------------------------------------------------------
# Main Loop
# ---------------------------------------------------------------------------

def apply_early_stability_decision(
    atomic_runtime: AtomicEvolutionRuntime,
    *,
    iteration: int,
    workspace_dir: Path,
    decision,
) -> str | None:
    """Restore a rejected Challenger immediately after paired validation."""
    if decision.action != "rollback" or not decision.freeze_evolution:
        return None
    result = atomic_runtime.apply_buffer_decision(
        iteration=iteration,
        workspace_dir=workspace_dir,
        decision=decision,
    )
    if result is None:
        raise RuntimeError(
            "Rollback decision did not produce a stability-buffer result"
        )
    return result


def resolve_iteration_evaluation_role(
    config: dict,
    atomic_runtime: AtomicEvolutionRuntime,
    task_reservation: TaskReservation | None,
) -> str | None:
    """Return the boundary/stability role for the current evaluation.

    Scheduled benchmarks provide the role explicitly. Harbor repeatedly
    evaluates one task set, so an active Challenger implies paired probation;
    otherwise the batch is discovery data.
    """
    if task_reservation is not None:
        return task_reservation.role
    if (
        evaluation_backend(config) != "harbor"
        or not atomic_runtime.dynamic_boundary.enabled
    ):
        return None
    if atomic_runtime.controller.state.active_candidate_id:
        return "probation"
    return "stream"


def selection_probe_key(
    atomic_runtime: AtomicEvolutionRuntime,
    *,
    selecting_initial_boundary: bool,
) -> str | None:
    """Resolve a worker's leaf key before its boundary state is initialized."""
    if not selecting_initial_boundary:
        return None
    active = atomic_runtime.dynamic_boundary.state.get("active_probe_unit_id")
    if active:
        return str(active)
    configured = (
        atomic_runtime.dynamic_boundary.policy.selection_probe_unit_ids
    )
    return configured[0] if len(configured) == 1 else None

def run_single_experiment(config: dict, config_path: str, experiment_name: str | None = None,
                          start_iteration: int = 1, skip_eval: bool = False) -> None:
    """Run the full evolution loop for a single experiment."""
    validate_vllm_runtime(config)
    validate_mode_config(config)
    source_dir = resolve_source_dir(config)
    agent_config_filename = config["agent_config_filename"]
    target_pass_rate = config["target_pass_rate"]
    max_iterations = config["max_iterations"]
    same_iteration_validation = bool(
        (config.get("experiment", {}) or {}).get(
            "same_iteration_validation", False
        )
    )
    code_agent_patch = deep_merge(
        config.get("code_agent_patch", {}), build_llm_extra_patch(config)
    )
    evolve_agent_patch = build_evolve_agent_patch(config.get("evolve_agent", {}))

    # Phase 0: Create/Resume experiment directory
    exp_dir = create_experiment_dir(config, config_path, experiment_name=experiment_name)
    workspace_dir = exp_dir / "workspace"

    is_new = init_workspace(source_dir, workspace_dir)

    # Phase 0.05: On resume, restore workspace and experiment metadata to the start iteration's state
    if not is_new and start_iteration > 1:
        pending_terminal_finalization = False
        task_schedule_path = exp_dir / "task_schedule.json"
        if task_schedule_path.exists():
            schedule_state = json.loads(task_schedule_path.read_text(encoding="utf-8"))
            start_reservation = (
                schedule_state.get("reservations", {}).get(str(start_iteration), {})
            )
            pending_terminal_finalization = (
                start_reservation.get("role") == "heldout"
                and start_reservation.get("status") == "evaluated"
            )
        snapshot_dir = exp_dir / "runs" / f"iteration_{start_iteration:03d}" / "input" / "workspace"
        if snapshot_dir.exists():
            print(f"[resume] Restoring workspace to iteration {start_iteration} snapshot ...")
            if restore_workspace_snapshot(exp_dir, workspace_dir, start_iteration):
                print(
                    f"[resume] Restored workspace from iteration {start_iteration} snapshot"
                )
            else:
                print(
                    f"[resume] Warning: could not restore iteration {start_iteration} snapshot"
                )
        else:
            print(f"[resume] No snapshot found for iteration {start_iteration}, using current workspace state")
        rollback_experiment_metadata(
            exp_dir,
            start_iteration,
            preserve_start_reservation=(skip_eval or pending_terminal_finalization),
        )
        if pending_terminal_finalization:
            print(
                "[resume] Preserved evaluated held-out reservation; "
                "terminal finalization will be replayed"
            )

    # Load atomic evolution state after resume metadata has been rewound.
    atomic_runtime = AtomicEvolutionRuntime(config, exp_dir)
    control_config = atomic_runtime.config
    stability_policy = atomic_runtime.policy
    periodic_full_policy = PeriodicFullEvaluationPolicy.from_config(config)

    # Phase 0.1: Apply patches
    evolve_agent_config_names = (
        "evolve_agent.yaml",
        "evolve_boundary_agent.yaml",
    )
    if is_new:
        # Fresh init: apply full patches (tool_call_mode, api_type, reasoning, etc.)
        apply_code_agent_patch(workspace_dir, agent_config_filename, code_agent_patch)
        for evolve_config_name in evolve_agent_config_names:
            apply_agent_yaml_patch(
                exp_dir / "evolve_agent" / evolve_config_name,
                evolve_agent_patch,
                label=f"evolve_agent_patch:{evolve_config_name}",
            )
    else:
        # Resume: re-apply LLM connection config from the current CLI yaml
        # to keep api_key/base_url/model in sync when the user switches providers.
        # code_agent.yaml uses ${env.LLM_*} so it picks up changes via set_llm_env();
        # evolve_agent.yaml stores values directly, so we must patch it explicitly.
        _llm_keys = ("api_key", "base_url", "model")

        _evolve_llm = get_llm_config(config, role="evolve")
        _evolve_llm_patch = {k: v for k, v in _evolve_llm.items() if k in _llm_keys and v}
        if _evolve_llm_patch:
            for evolve_config_name in evolve_agent_config_names:
                apply_agent_yaml_patch(
                    exp_dir / "evolve_agent" / evolve_config_name,
                    {"llm_config": _evolve_llm_patch},
                    label=f"resume_evolve_agent_llm:{evolve_config_name}",
                )

    # Serving-layer overrides (e.g. vllm.disable_thinking) must survive resume:
    # the workspace code_agent.yaml is restored from an older snapshot on resume.
    # apply_serving_options_to_agent syncs them idempotently and strips stale
    # keys from earlier buggy versions. On fresh init this is a no-op because
    # the overrides are already merged into code_agent_patch above. The evolve
    # agent shares the same serving model, so the same override is applied to
    # its config too.
    apply_serving_options_to_agent(workspace_dir, agent_config_filename, config)
    for evolve_config_name in evolve_agent_config_names:
        apply_serving_options_to_agent(
            exp_dir / "evolve_agent", evolve_config_name, config
        )
    if is_new:
        commit_runtime_agent_config(workspace_dir, agent_config_filename)

    experiment_timeout = int(config.get("experiment_timeout_minutes") or 0)
    experiment_start = time.monotonic()

    llm_cfg = get_llm_config(config, role="agent")
    evolve_llm_cfg = get_llm_config(config, role="evolve")
    if config.get("experiment", {}).get("require_same_model", False):
        if llm_cfg.get("model") != evolve_llm_cfg.get("model"):
            raise ValueError(
                "experiment.require_same_model is enabled but the effective "
                f"models differ: {llm_cfg.get('model')} != {evolve_llm_cfg.get('model')}"
            )
    # Native evaluators spawn local worker processes and consume the same
    # environment-based NexAU agent configuration as Harbor workers.
    set_llm_env(llm_cfg)
    meta_name = config.get("_meta", {}).get("_name", "")
    exp_k = rollout_k(config)
    print(f"\n{'='*60}")
    print("Agentic Harness Engineering Automated Evolution System")
    print(f"Experiment directory: {exp_dir.name}")
    if meta_name:
        print(f"Experiment name: {meta_name}")
    print(f"Target pass rate: {target_pass_rate:.0%}")
    print(f"Max iterations: {max_iterations}")
    if exp_k > 1:
        print(f"Rollout k: {exp_k}")
    print(f"Evaluation backend: {evaluation_backend(config)}")
    print(f"Evolution boundary: {evolution_boundary(config)}")
    if control_config.get("enabled", False):
        print(
            "Atomic evolution control: enabled "
            f"(probation={stability_policy.probation_windows}, "
            "max_changed_leaves_per_candidate="
            f"{stability_policy.max_leaf_changes})"
        )
    if periodic_full_policy.enabled:
        print(
            "Periodic full evaluation: every "
            f"{periodic_full_policy.interval_iterations} iterations; "
            f"moving-average window={periodic_full_policy.moving_average_window}; "
            f"horizon={periodic_full_policy.selection_horizon}"
        )
    print(f"Data source: {data_source_label(config)}")
    print(f"Agent model: {llm_cfg['model']}")
    print(f"Evolve model: {evolve_llm_cfg['model']}")
    if experiment_timeout > 0:
        print(f"Experiment timeout: {experiment_timeout} min")
    if evaluation_backend(config) == "harbor":
        print(f"Per-evaluation timeout: {config.get('harbor_job_timeout_minutes', 0) or 'unlimited'} min")
    print(f"{'='*60}\n")

    def check_experiment_timeout():
        if experiment_timeout > 0:
            elapsed = (time.monotonic() - experiment_start) / 60
            if elapsed > experiment_timeout:
                raise ExperimentTimeoutError(
                    f"Experiment timeout: ran {elapsed:.1f} min, exceeded limit of {experiment_timeout} min"
                )

    task_scheduler: TaskBatchScheduler | None = None
    backend = evaluation_backend(config)
    task_schedule_config = config.get("evaluation", {}).get("harbor", {}).get("task_schedule", {})
    if task_schedule_config:
        task_scheduler = TaskBatchScheduler(
            exp_dir, task_schedule_config, project_dir=PROJECT_DIR
        )
        print(
            "Task schedule: fixed manifest "
            f"{task_scheduler.manifest.path} "
            f"(stream cursor={task_scheduler.state['stream_cursor']}, "
            f"batch={task_scheduler.batch_size})"
        )

    try:
        for iteration in range(start_iteration, max_iterations + 1):
            check_experiment_timeout()

            _iter_start = time.monotonic()
            _iter_timing: dict[str, float] = {}

            print(f"\n{'='*60}")
            print(f"  Iteration {iteration}/{max_iterations}")
            if experiment_timeout > 0:
                elapsed = (time.monotonic() - experiment_start) / 60
                print(f"  Running for {elapsed:.1f}/{experiment_timeout} min")
            print(f"{'='*60}\n")

            subprocess.run(
                ["git", "tag", f"iteration_{iteration}_before"],
                cwd=workspace_dir, capture_output=True,
            )

            iteration_dir = exp_dir / "runs" / f"iteration_{iteration:03d}"
            iteration_dir.mkdir(parents=True, exist_ok=True)

            task_reservation: TaskReservation | None = None
            if task_scheduler is not None:
                if skip_eval:
                    task_reservation = task_scheduler.reservation_for(iteration)
                    if task_reservation is None:
                        raise RuntimeError(
                            "--skip-eval cannot create a new task reservation; "
                            "resume an iteration that already has a completed reservation"
                        )
                else:
                    try:
                        free_selection_worker = (
                            config.get("_free_initial_boundary_worker", {}) or {}
                        )
                        selecting_initial_boundary = bool(
                            free_selection_worker
                        ) or (
                            atomic_runtime.dynamic_boundary.selecting_initial_boundary
                        )
                        reservation_formal_iteration = (
                            0
                            if selecting_initial_boundary
                            else int(
                                atomic_runtime.dynamic_boundary.state.get(
                                    "formal_stream_batches_seen", 0
                                )
                            )
                            + 1
                        )
                        task_reservation = task_scheduler.reserve(
                            iteration,
                            active_candidate=bool(
                                atomic_runtime.controller.state.active_candidate_id
                            ),
                            selection_batch_size=(
                                int(free_selection_worker["probe_task_count"])
                                if free_selection_worker
                                else atomic_runtime.dynamic_boundary.policy.selection_probe_task_count
                                if selecting_initial_boundary
                                else None
                            ),
                            selection_probe_key=(
                                str(free_selection_worker["probe_key"])
                                if free_selection_worker
                                else selection_probe_key(
                                    atomic_runtime,
                                    selecting_initial_boundary=(
                                        selecting_initial_boundary
                                    ),
                                )
                            ),
                            formal_iteration=reservation_formal_iteration,
                        )
                    except StopIteration:
                        print("[task-schedule] stream exhausted; experiment complete")
                        break
                config["task_names"] = [task.id for task in task_reservation.tasks]
                reuse_label = " reused" if task_reservation.reused else ""
                print(
                    f"[task-schedule] iteration {iteration}: "
                    f"role={task_reservation.role}, "
                    f"schedule_phase={task_reservation.schedule_phase}, "
                    f"formal_iteration={task_reservation.formal_iteration}, "
                    f"seed={task_scheduler.schedule_seed or 'manifest-order'}, "
                    f"tasks={len(task_reservation.tasks)}, "
                    f"cursor={task_reservation.cursor_before}->"
                    f"{task_reservation.cursor_after}{reuse_label}, "
                    f"selection_cursor={task_scheduler.state.get('selection_cursor', 0)}, "
                    f"formal_cursor={task_scheduler.state.get('stream_cursor', 0)}"
                )

            # Stable and context-only conditions enforce their boundary over the
            # entire iteration, including evaluation side effects.
            boundary_snapshot = snapshot_workspace(workspace_dir)

            input_dir = iteration_dir / "input"
            input_dir.mkdir(parents=True, exist_ok=True)
            snapshot_dir = input_dir / "workspace"
            if not snapshot_dir.exists():
                shutil.copytree(workspace_dir, snapshot_dir, ignore=shutil.ignore_patterns(".git"))
                print(f"[snapshot] Backed up workspace to {snapshot_dir.relative_to(exp_dir)}")
            else:
                print("[snapshot] Workspace snapshot already exists, skipping")

            current_leaf_index = atomic_runtime.index_snapshot(
                input_dir, snapshot_dir, iteration=iteration
            )
            if current_leaf_index is not None:
                evolvable_leaf_count = sum(
                    leaf.mutability == LeafMutability.EVOLVABLE
                    for leaf in current_leaf_index.values()
                )
                guard_leaf_count = len(current_leaf_index) - evolvable_leaf_count
                print(
                    f"[boundary] Indexed {evolvable_leaf_count} evolvable Harness "
                    f"leaves ({guard_leaf_count} structural guard atoms excluded "
                    "from B_t)"
                )

            # Phase 1: Evaluation
            _phase1_start = time.monotonic()
            scheduled_evaluation = (
                task_scheduler.evaluated_result_for(iteration)
                if task_scheduler is not None
                and task_reservation is not None
                and task_reservation.terminal
                else None
            )
            if scheduled_evaluation is not None:
                job_dir, stats = scheduled_evaluation
                print(
                    "[eval] Reusing durable held-out evaluation; "
                    "retrying terminal finalization only"
                )
            else:
                benchmark_dir = input_dir / "benchmark"
                benchmark_dir.mkdir(parents=True, exist_ok=True)
                try:
                    if skip_eval:
                        job_dir = (
                            task_scheduler.completed_job_for(iteration)
                            if task_scheduler is not None
                            else None
                        )
                        if job_dir is None:
                            job_dir = find_latest_job_dir(benchmark_dir)
                        if job_dir is None:
                            job_dir = find_latest_job_dir(iteration_dir)
                        if job_dir is None:
                            job_dir = find_latest_job_dir(ROOT_DIR / "jobs")
                        if job_dir is None:
                            print("[error] --skip-eval but no job directory found")
                            sys.exit(1)
                        print(f"[eval] Skipping evaluation, using existing results: {job_dir.name}")
                        skip_eval = False
                    else:
                        job_dir = run_configured_evaluation(
                            config,
                            project_dir=PROJECT_DIR,
                            workspace_dir=workspace_dir,
                            agent_config_filename=agent_config_filename,
                            jobs_dir=benchmark_dir,
                            harbor_runner=run_harbor,
                        )
                except HarborJobTimeoutError as e:
                    print(f"\n[timeout] {e}")
                    print("[timeout] No available evaluation results, skipping this iteration")
                    continue

                # Phase 2: Statistics
                k = rollout_k(config)
                stats = compute_stats(job_dir, k=k)
                stats = augment_evaluation_stats(config, job_dir, stats)

            if same_iteration_validation and not (task_reservation and task_reservation.terminal):
                validate_paired_stats(stats, config.get("task_names") or stats.get("task_results", {}), expected_k=rollout_k(config))

            if task_scheduler is not None and task_reservation is not None:
                if task_reservation.terminal:
                    task_scheduler.mark_evaluated(task_reservation, job_dir, stats)
                else:
                    task_scheduler.mark_completed(task_reservation, job_dir, stats)

            _iter_timing["eval_min"] = round((time.monotonic() - _phase1_start) / 60, 1)
            _phase2_start = time.monotonic()

            k = rollout_k(config)
            pass_rate = stats["pass_rate"]
            n_pass = stats["n_pass"]
            n_total = stats["n_total"]
            evaluation_role = resolve_iteration_evaluation_role(
                config,
                atomic_runtime,
                task_reservation,
            )
            batch_trajectory_dir = write_batch_trajectory_environment(
                iteration_dir=iteration_dir,
                job_dir=job_dir,
                iteration=iteration,
                task_results=stats.get("task_results", {}),
                timeout_tasks=stats.get("timeout_tasks") or (),
                evaluation_role=evaluation_role,
            )
            batch_trajectory_path = str(batch_trajectory_dir.relative_to(exp_dir))
            print(
                f"[evidence] Recorded complete batch trajectories at "
                f"{batch_trajectory_path}",
                flush=True,
            )

            # A fixed probation baseline is evaluated before the first stream
            # update.  It seeds a like-for-like Challenger comparison and is
            # deliberately excluded from debugging and evolution history.
            if evaluation_role == "probation_baseline":
                if task_reservation is not None:
                    assert task_scheduler is not None
                    task_scheduler.record_probation_baseline(
                        task_reservation, stats, source="initial_champion"
                    )
                atomic_runtime.controller.bootstrap_champion(iteration, stats)
                initial_seed = atomic_runtime.initialize_boundary_from_probation_baseline(
                    leaves=current_leaf_index,
                    iteration=iteration,
                    stats=stats,
                    input_dir=input_dir,
                )
                if atomic_runtime.dynamic_boundary.enabled:
                    print(
                        "[dynamic-boundary] initialized B_0: "
                        f"{len(initial_seed)} editable leaves",
                        flush=True,
                    )
                baseline_owner = (
                    "task-schedule" if task_reservation is not None else "harbor"
                )
                print(
                    f"[{baseline_owner}] recorded fixed probation baseline; "
                    + (
                        "continuing into the first same-iteration Harness update"
                        if same_iteration_validation
                        else "no Harness update was performed"
                    )
                )
                if not same_iteration_validation:
                    _iter_timing["total_min"] = round(
                        (time.monotonic() - _iter_start) / 60, 1
                    )
                    update_iteration_scores(
                        exp_dir,
                        config,
                        iteration,
                        pass_rate,
                        n_pass,
                        n_total,
                        job_dir,
                        n_exception=stats["n_exception"],
                        stats=stats,
                        timing=_iter_timing,
                        evaluation_role=evaluation_role,
                    )
                    checkpoint_and_run_periodic_full_evaluation(
                        config=config,
                        exp_dir=exp_dir,
                        workspace_dir=workspace_dir,
                        agent_config_filename=agent_config_filename,
                        iteration=iteration,
                        pass_rate=pass_rate,
                        evaluation_role=evaluation_role,
                        policy=periodic_full_policy,
                        atomic_runtime=atomic_runtime,
                        task_scheduler=task_scheduler,
                    )
                    continue
                evaluation_role = "stream"

            # Held-out is terminal measurement only. It is recorded in the
            # batch trajectory environment but never reaches the controller or
            # Evolve Agent.
            if task_reservation is not None and task_reservation.terminal:
                heldout_result = {
                    "iteration": iteration,
                    "manifest_path": str(task_scheduler.manifest.path),
                    "manifest_sha256": task_scheduler.manifest.sha256,
                    "task_ids": [task.id for task in task_reservation.tasks],
                    "job_dir": str(job_dir.resolve()),
                    "stats": stats,
                }
                heldout_path = exp_dir / "heldout_result.json"
                heldout_temporary = heldout_path.with_suffix(".json.tmp")
                heldout_temporary.write_text(
                    json.dumps(heldout_result, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                heldout_temporary.replace(heldout_path)
                _iter_timing["total_min"] = round(
                    (time.monotonic() - _iter_start) / 60, 1
                )
                update_iteration_scores(
                    exp_dir,
                    config,
                    iteration,
                    pass_rate,
                    n_pass,
                    n_total,
                    job_dir,
                    n_exception=stats["n_exception"],
                    stats=stats,
                    timing=_iter_timing,
                    evaluation_role=task_reservation.role,
                )
                # Publication is the commit point.  Until both result files are
                # durable, the reservation remains replayable as "evaluated".
                task_scheduler.mark_completed(task_reservation, job_dir, stats)
                print(
                    f"[task-schedule] held-out complete: {pass_rate:.1%} "
                    f"({n_pass}/{n_total}); evolution stopped"
                )
                break

            # Phase 2.4: Task stability tracking
            task_history = update_task_history(exp_dir, iteration, stats["task_results"],
                                              per_task_rollouts=stats.get("per_task_rollouts"))
            stability = compute_task_stability(task_history)

            # Load previous iteration results from task_history for diff, avoiding re-computing stats
            prev_stats = None
            prev_task_results = None
            prev_rollouts = None
            if iteration > 1:
                prev_task_results = {}
                prev_rollouts = {}
                for task_name, entries in task_history.items():
                    for entry in entries:
                        if entry[0] == iteration - 1:
                            prev_task_results[task_name] = entry[1]
                            if len(entry) >= 3:
                                prev_rollouts[task_name] = entry[2]
                if not prev_task_results:
                    prev_task_results = None
                    prev_rollouts = None
                else:
                    if not prev_rollouts:
                        prev_rollouts = None
                    scores_path = exp_dir / "iteration_scores.yaml"
                    if scores_path.exists():
                        with open(scores_path, encoding="utf-8") as f:
                            scores_data = yaml.safe_load(f) or {}
                        for s in scores_data.get("scores", []):
                            if s["iteration"] == iteration - 1:
                                prev_stats = {
                                    "pass_rate": s.get("pass_rate", 0),
                                }
                                break

            # Consecutive stream batches are intentionally disjoint.  Only
            # compute task transitions when both iterations used identical
            # task identities (notably repeated probation windows).
            if task_scheduler is not None and task_reservation is not None:
                if task_reservation.role == "probation":
                    probation_baseline = task_scheduler.probation_baseline_stats
                    if probation_baseline is None:
                        raise RuntimeError(
                            "Probation evaluation has no persisted Champion baseline"
                        )
                    prev_stats = {
                        "pass_rate": probation_baseline["pass_rate"]
                    }
                    prev_task_results = dict(
                        probation_baseline.get("task_results", {})
                    )
                    prev_rollouts = None
                else:
                    previous_reservation = task_scheduler.reservation_for(iteration - 1)
                    same_tasks = (
                        previous_reservation is not None
                        and [task.id for task in previous_reservation.tasks]
                        == [task.id for task in task_reservation.tasks]
                    )
                    if not same_tasks:
                        prev_stats = None
                        prev_task_results = None
                        prev_rollouts = None

                if not prev_task_results:
                    prev_stats = None
                    prev_task_results = None
                    prev_rollouts = None

            diff = compute_iteration_diff(stats["task_results"], prev_task_results,
                                          current_rollouts=stats.get("per_task_rollouts"),
                                          prev_rollouts=prev_rollouts)

            comparison_label = None
            if evaluation_role == "probation":
                comparison_label = "Champion probation baseline"
            update_history_before(
                exp_dir,
                iteration,
                stats,
                job_dir,
                diff=diff,
                comparison_label=comparison_label,
            )

            # Phase 2.8: Update best-ever
            if task_scheduler is None:
                best_ever, best_updated = update_best_ever_state(
                    exp_dir, iteration, stats
                )
            else:
                # Scores from disjoint stream batches and the fixed probation
                # set are not a single comparable "best ever" series.
                best_ever, best_updated = None, False
            if best_updated:
                print(
                    f"[best] Updated best-ever: iteration {iteration}, "
                    f"pass rate {stats['pass_rate']:.1%}"
                )

            control_decision = atomic_runtime.observe(
                iteration,
                stats,
                diff,
                paired_boundary_evidence=evaluation_role == "probation",
            )
            if (
                task_scheduler is not None
                and task_reservation is not None
                and task_reservation.role == "probation"
                and control_decision.action == "promote"
            ):
                task_scheduler.record_probation_baseline(
                    task_reservation,
                    stats,
                    source=control_decision.candidate_id or "promoted_candidate",
                )
            if stability_policy.enabled:
                print(
                    f"[stability] {control_decision.action}: "
                    f"{control_decision.reason}"
                )

            # Apply the configured rollback decision before further analysis.
            # Cumulative evolution retains ordinary performance regressions.
            early_stability_result = apply_early_stability_decision(
                atomic_runtime,
                iteration=iteration,
                workspace_dir=workspace_dir,
                decision=control_decision,
            )
            if early_stability_result is not None:
                print(
                    "[stability] immediate rollback after paired validation: "
                    f"{early_stability_result}",
                    flush=True,
                )

            if evolution_boundary(config) in {"stable", "context_only"}:
                assert_only_allowed_changes(
                    boundary_snapshot,
                    snapshot_workspace(workspace_dir),
                    set(),
                )

            target_metric = stats["pass_rate"]
            _train_phase = (
                int((config.get("experiment", {}) or {}).get("train_iterations", 0))
                > 0
                and iteration <= int(
                    (config.get("experiment", {}) or {}).get("train_iterations", 0)
                )
            )
            # Training-phase scores measure playbook-building feed, not the final
            # metric, so never short-circuit the loop on them.
            if (
                target_metric >= target_pass_rate
                and not _train_phase
                and control_decision.target_confirmed
                and task_scheduler is None
            ):
                _iter_timing["total_min"] = round((time.monotonic() - _iter_start) / 60, 1)
                update_iteration_scores(exp_dir, config, iteration, pass_rate, n_pass, n_total, job_dir,
                                        n_exception=stats["n_exception"],
                                        stats=stats, timing=_iter_timing,
                                        evaluation_role=evaluation_role)
                checkpoint_and_run_periodic_full_evaluation(
                    config=config,
                    exp_dir=exp_dir,
                    workspace_dir=workspace_dir,
                    agent_config_filename=agent_config_filename,
                    iteration=iteration,
                    pass_rate=pass_rate,
                    evaluation_role=evaluation_role,
                    policy=periodic_full_policy,
                    atomic_runtime=atomic_runtime,
                    task_scheduler=task_scheduler,
                )
                print(f"\n{'='*60}")
                print(f"  Target achieved! Pass rate: {target_metric:.1%} >= {target_pass_rate:.0%}")
                print(f"{'='*60}\n")
                break

            check_experiment_timeout()

            # Load historical trends
            scores_trend = None
            scores_path = exp_dir / "iteration_scores.yaml"
            if scores_path.exists():
                with open(scores_path, encoding="utf-8") as f:
                    scores_data = yaml.safe_load(f) or {}
                scores_trend = scores_data.get("scores", [])
                if task_reservation is not None:
                    scores_trend = [
                        item
                        for item in scores_trend
                        if item.get("evaluation_role") == task_reservation.role
                    ]

            boundary_prepare_events = atomic_runtime.prepare_boundary_batch(
                iteration=iteration,
                input_dir=input_dir,
                leaves=current_leaf_index,
                evaluation_role=evaluation_role,
            )
            for event in boundary_prepare_events:
                print(f"[dynamic-boundary] {event}")
            selection_probe_active = (
                atomic_runtime.dynamic_boundary.selecting_initial_boundary
            )

            _iter_timing["evidence_min"] = round((time.monotonic() - _phase2_start) / 60, 1)
            _phase3_start = time.monotonic()
            _phase3_validation_seconds = 0.0
            boundary_batch_ran = False
            boundary_selected_leaf_ids: list[str] = []
            discovery_stats = stats
            discovery_job_dir = job_dir
            registration = None
            validation_outcome: dict | None = None
            evolution_abort_reason: str | None = None

            # Phase 3: Stability buffers may hold a candidate unchanged for
            # another validation window, or restore the last Champion.
            buffered_result = early_stability_result
            if buffered_result is None:
                buffered_result = atomic_runtime.apply_buffer_decision(
                    iteration=iteration,
                    workspace_dir=workspace_dir,
                    decision=control_decision,
                )
            if buffered_result is not None:
                evolve_result = buffered_result
                print(f"[evolve:stability-buffer] {evolve_result}", flush=True)
                save_evolve_summary(iteration_dir, iteration, evolve_result)
                update_history_after(exp_dir, iteration, evolve_result)
                git_tag_and_commit(workspace_dir, iteration, evolve_result)
            else:
                # Restricted strategies are implemented outside this
                # orchestrator and enforce their allowed workspace diff.
                restricted_result = run_restricted_evolution(
                    config,
                    workspace_dir=workspace_dir,
                    job_dir=job_dir,
                    iteration_dir=iteration_dir,
                    before_snapshot=boundary_snapshot,
                    evolve_llm=evolve_llm_cfg,
                    iteration=iteration,
                )
                if restricted_result is not None:
                    evolve_result = restricted_result
                    print(f"[evolve:{evolution_boundary(config)}] {evolve_result}", flush=True)
                    save_evolve_summary(iteration_dir, iteration, evolve_result)
                    update_history_after(exp_dir, iteration, evolve_result)
                    git_tag_and_commit(workspace_dir, iteration, evolve_result)
                else:
                    free_selection_worker = bool(
                        config.get("_free_initial_boundary_worker")
                    )
                    free_selection_worker_config = (
                        config.get("_free_initial_boundary_worker", {}) or {}
                    )
                    query = build_evolution_query(
                        iteration=iteration,
                        stats=stats,
                        job_dir=job_dir,
                        iteration_dir=iteration_dir,
                        prev_stats=prev_stats,
                        diff=diff,
                        stability=stability,
                        best_ever=best_ever,
                        scores_trend=scores_trend,
                        batch_trajectory_path=batch_trajectory_path,
                        evolution_control=(
                            None if free_selection_worker else control_config
                        ),
                        evaluation_role=evaluation_role,
                        controller_state=(
                            None
                            if free_selection_worker
                            else atomic_runtime.controller.state.to_dict()
                        ),
                        modification_boundary=(
                            None
                            if free_selection_worker
                            else atomic_runtime.modification_boundary_context(
                                current_leaf_index
                            )
                        ),
                        free_initial_boundary_exploration=free_selection_worker,
                        free_initial_boundary_read_only_paths=(
                            list(
                                free_selection_worker_config.get(
                                    "read_only_paths", []
                                )
                                or []
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else []
                        ),
                        free_initial_boundary_frontier_leaf_ids=(
                            list(
                                free_selection_worker_config.get(
                                    "soft_frontier_leaf_ids", []
                                )
                                or []
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else []
                        ),
                        free_initial_boundary_blocked_leaf_ids=(
                            list(
                                free_selection_worker_config.get(
                                    "blocked_leaf_ids", []
                                )
                                or []
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else []
                        ),
                        free_initial_boundary_permanently_locked_leaf_ids=(
                            list(
                                free_selection_worker_config.get(
                                    "permanently_locked_leaf_ids", []
                                )
                                or []
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else []
                        ),
                        free_initial_boundary_visit_capped_leaf_ids=(
                            list(
                                free_selection_worker_config.get(
                                    "visit_capped_leaf_ids", []
                                )
                                or []
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else []
                        ),
                        free_initial_boundary_visit_counts=(
                            dict(
                                free_selection_worker_config.get(
                                    "visit_counts", {}
                                )
                                or {}
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else {}
                        ),
                        free_initial_boundary_visited_count=(
                            len(
                                free_selection_worker_config.get(
                                    "visited_leaf_ids", []
                                )
                                or []
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else 0
                        ),
                        free_initial_boundary_universe_count=(
                            int(
                                free_selection_worker_config.get(
                                    "leaf_universe_count", 0
                                )
                                or 0
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else 0
                        ),
                        free_initial_boundary_max_modifications_per_leaf=(
                            int(
                                free_selection_worker_config.get(
                                    "max_modifications_per_leaf", 2
                                )
                                or 2
                            )
                            if isinstance(free_selection_worker_config, dict)
                            else 2
                        ),
                    )
                    print(
                        f"[evolve] Phase 3: evolution (iteration {iteration}, job_dir={job_dir.name})",
                        flush=True,
                    )
                    try:
                        evolve_result = run_evolve_agent(
                            config,
                            exp_dir,
                            iteration,
                            query,
                            job_dir,
                            iteration_dir,
                        )
                    except Exception:
                        if not restore_workspace_snapshot(
                            exp_dir, workspace_dir, iteration
                        ):
                            raise RuntimeError(
                                "Evolve agent failed and the iteration snapshot "
                                "could not be restored"
                            )
                        git_tag_and_commit(
                            workspace_dir,
                            iteration,
                            "incomplete evolution exception restored input snapshot",
                        )
                        print(
                            "[evolve] Agent raised an exception; restored the "
                            "iteration input snapshot before stopping",
                            flush=True,
                        )
                        raise
                    boundary_batch_ran = True
                    evolution_abort_reason = incomplete_evolve_reason(evolve_result)

                    save_evolve_summary(iteration_dir, iteration, evolve_result)
                    update_history_after(exp_dir, iteration, evolve_result)
                    if evolution_abort_reason is not None:
                        if not restore_workspace_snapshot(
                            exp_dir, workspace_dir, iteration
                        ):
                            raise RuntimeError(
                                "Incomplete evolve run could not restore the "
                                "iteration input snapshot"
                            )
                        git_tag_and_commit(
                            workspace_dir,
                            iteration,
                            "incomplete evolution restored input snapshot: "
                            f"{evolution_abort_reason}",
                        )
                        print(
                            "[evolve] Incomplete output rejected; restored the "
                            "iteration input snapshot and skipped candidate "
                            f"registration ({evolution_abort_reason})",
                            flush=True,
                        )
                    else:
                        git_tag_and_commit(workspace_dir, iteration, evolve_result)
                    archived = archive_change_manifest(exp_dir, iteration)
                    if archived:
                        print(
                            f"[manifest] Archived change manifest to "
                            f"{archived.relative_to(exp_dir)}"
                        )

                # Register the just-produced workspace as a Challenger.  The
                # next evaluation supplies the first outcome observation.
                if (
                    stability_policy.enabled
                    and evolution_boundary(config) == "full"
                    and evolution_abort_reason is None
                ):
                    registration = atomic_runtime.register_produced_candidate(
                        iteration=iteration,
                        stats=stats,
                        snapshot_dir=snapshot_dir,
                        workspace_dir=workspace_dir,
                        baseline_stats=(
                            stats
                            if same_iteration_validation
                            else (
                                task_scheduler.probation_baseline_stats
                                if task_scheduler is not None
                                else None
                            )
                        ),
                    )
                    if registration.candidate_id:
                        boundary_selected_leaf_ids = registration.leaf_ids
                        print(
                            f"[stability] Registered {registration.candidate_id} "
                            f"as {registration.status} "
                            f"({registration.leaf_count} leaves)"
                        )
                    if registration.reason:
                        print(
                            f"[stability] Quarantine reason: {registration.reason}"
                        )
                    if registration.restored:
                        print(
                            "[stability] Quarantine rejection restored the "
                            "current Champion before evaluation"
                        )
                        git_tag_and_commit(
                            workspace_dir,
                            iteration,
                            "stability quarantine rollback to Champion",
                        )

                    if (
                        same_iteration_validation
                        and registration.candidate_id
                        and not registration.restored
                    ):
                        validation_start = time.monotonic()
                        validation_jobs_dir = (
                            iteration_dir / "validation" / "benchmark"
                        )
                        validation_jobs_dir.mkdir(parents=True, exist_ok=True)
                        print(
                            "[validation] Re-running the same "
                            f"{int(stats.get('n_total', 0))}-task batch on "
                            f"{registration.candidate_id}",
                            flush=True,
                        )
                        with atomic_runtime.paired_validation_guard(
                            iteration=iteration, workspace_dir=workspace_dir,
                        ):
                            validation_job_dir = run_harbor(
                                config,
                                workspace_dir,
                                agent_config_filename,
                                validation_jobs_dir,
                            )
                            validation_stats = compute_stats(validation_job_dir, k=k)
                            validation_stats = augment_evaluation_stats(
                                config, validation_job_dir, validation_stats
                            )
                            validation_trajectory_dir = (
                                write_batch_trajectory_environment(
                                    iteration_dir=iteration_dir / "validation",
                                    job_dir=validation_job_dir,
                                    iteration=iteration,
                                    task_results=validation_stats.get(
                                        "task_results", {}
                                    ),
                                    timeout_tasks=validation_stats.get(
                                        "timeout_tasks"
                                    )
                                    or (),
                                    evaluation_role="probation",
                                )
                            )
                            validate_paired_stats(validation_stats, stats["task_results"], expected_k=k)
                            validation_diff = compute_iteration_diff(
                                validation_stats["task_results"],
                                stats.get("task_results"),
                                current_rollouts=validation_stats.get(
                                    "per_task_rollouts"
                                ),
                                prev_rollouts=stats.get("per_task_rollouts"),
                            )
                            validation_decision = atomic_runtime.observe(
                                iteration,
                                validation_stats,
                                validation_diff,
                                paired_boundary_evidence=True,
                                allow_same_iteration=True,
                            )
                        rollback_result = apply_early_stability_decision(
                            atomic_runtime,
                            iteration=iteration,
                            workspace_dir=workspace_dir,
                            decision=validation_decision,
                        )
                        if rollback_result is not None:
                            print(
                                "[validation] immediate rollback: "
                                f"{rollback_result}",
                                flush=True,
                            )
                            git_tag_and_commit(
                                workspace_dir,
                                iteration,
                                "same-iteration validation rollback to Champion",
                            )
                        elif validation_decision.action in {"promote", "retain"}:
                            stats = validation_stats
                            job_dir = validation_job_dir
                            pass_rate = stats["pass_rate"]
                            n_pass = stats["n_pass"]
                            n_total = stats["n_total"]
                            print(
                                f"[validation] Candidate {validation_decision.action} on the same "
                                f"batch: {pass_rate:.1%} ({n_pass}/{n_total})",
                                flush=True,
                            )
                        else:
                            raise RuntimeError(
                                "same_iteration_validation requires exactly one "
                                "probation window; controller returned "
                                f"{validation_decision.action!r}"
                            )
                        registration.status = atomic_runtime.controller.state.candidates[
                            registration.candidate_id
                        ].status.value
                        validation_outcome = {
                            "candidate_id": registration.candidate_id,
                            "action": validation_decision.action,
                            "reason": validation_decision.reason,
                            "baseline_job_dir": str(discovery_job_dir.resolve()),
                            "validation_job_dir": str(validation_job_dir.resolve()),
                            "baseline_stats": discovery_stats,
                            "validation_stats": validation_stats,
                            "validation_trajectory_dir": str(
                                validation_trajectory_dir.relative_to(exp_dir)
                            ),
                        }
                        validation_path = (
                            iteration_dir / "validation" / "result.json"
                        )
                        validation_path.write_text(
                            json.dumps(
                                validation_outcome,
                                ensure_ascii=False,
                                indent=2,
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        validation_seconds = time.monotonic() - validation_start
                        _phase3_validation_seconds += validation_seconds
                        _iter_timing["validation_min"] = round(
                            validation_seconds / 60, 1
                        )

                # Score and contract the actual diff before the read-only review,
                # so expansion is based on the authoritative post-outcome B_t and
                # newly admitted leaves cannot be aged out in the same update.
                if boundary_batch_ran:
                    boundary_events = atomic_runtime.finalize_boundary_batch(
                        iteration=iteration,
                        leaves=current_leaf_index,
                        selected_leaf_ids=boundary_selected_leaf_ids,
                        evaluation_role=evaluation_role,
                    )
                    for event in boundary_events:
                        print(f"[dynamic-boundary] {event}")

                if selection_probe_active and boundary_batch_ran:
                    restore_event = atomic_runtime.discard_initial_boundary_probe(
                        iteration=iteration,
                        workspace_dir=workspace_dir,
                        baseline_stats=discovery_stats,
                    )
                    print(f"[initial-boundary] {restore_event}", flush=True)
                    git_tag_and_commit(
                        workspace_dir,
                        iteration,
                        "discarded initial-boundary probe and restored H0",
                    )
                    # The iteration score represents the harness that actually
                    # survives the probe. The paired challenger result remains
                    # in validation/result.json and boundary selection state.
                    stats = discovery_stats
                    job_dir = discovery_job_dir
                    pass_rate = stats["pass_rate"]
                    n_pass = stats["n_pass"]
                    n_total = stats["n_total"]

                if (
                    boundary_batch_ran
                    and not selection_probe_active
                    and atomic_runtime.dynamic_boundary.should_run_boundary_review
                ):
                    atomic_runtime.dynamic_boundary.refresh_public_snapshot(
                        input_dir, current_leaf_index, iteration=iteration
                    )
                    controller_outcome = build_boundary_review_outcome(
                        registration=registration,
                        validation_outcome=validation_outcome,
                        snapshot_dir=snapshot_dir,
                        workspace_dir=workspace_dir,
                        evolution_abort_reason=evolution_abort_reason,
                    )
                    boundary_query = build_boundary_expansion_query(
                        evolve_result=evolve_result,
                        max_leaves=(
                            atomic_runtime.dynamic_boundary.policy.max_expand_per_update
                        ),
                        controller_outcome=controller_outcome,
                        boundary_context=(
                            atomic_runtime.modification_boundary_context(
                                current_leaf_index
                            )
                        ),
                    )
                    boundary_workspace_snapshot = snapshot_workspace(workspace_dir)
                    boundary_result = run_evolve_agent(
                        config,
                        exp_dir,
                        iteration,
                        boundary_query,
                        job_dir,
                        iteration_dir,
                        phase="boundary",
                    )
                    boundary_artifact = (
                        iteration_dir / "evolve" / "boundary_decision.json"
                    )
                    boundary_artifact.parent.mkdir(parents=True, exist_ok=True)
                    boundary_raw_artifact = (
                        iteration_dir / "evolve" / "boundary_decision.raw.txt"
                    )
                    boundary_raw_artifact.write_text(
                        boundary_result + "\n", encoding="utf-8"
                    )
                    if snapshot_workspace(workspace_dir) != boundary_workspace_snapshot:
                        raise RuntimeError(
                            "Read-only boundary review modified the workspace; "
                            "stopping before the next evaluation"
                        )
                    boundary_abort_reason = incomplete_evolve_reason(boundary_result)
                    if boundary_abort_reason is None:
                        boundary_decision = parse_boundary_expansion(boundary_result)
                        boundary_leaf_ids = list(boundary_decision.leaf_ids)
                        boundary_reason = boundary_decision.reason
                        boundary_parse_error = boundary_decision.parse_error
                    else:
                        boundary_leaf_ids = []
                        boundary_reason = ""
                        boundary_parse_error = (
                            "Boundary review stopped incomplete: "
                            f"{boundary_abort_reason}"
                        )
                    boundary_artifact.write_text(
                        json.dumps(
                            {
                                "leaf_ids": boundary_leaf_ids,
                                "reason": boundary_reason,
                                "parse_error": boundary_parse_error,
                                "completed": boundary_abort_reason is None,
                                "abort_reason": boundary_abort_reason,
                                "raw_result_path": boundary_raw_artifact.name,
                            },
                            ensure_ascii=False,
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    if boundary_parse_error:
                        print(
                            "[dynamic-boundary] ignored invalid boundary review: "
                            f"{boundary_parse_error}",
                            flush=True,
                        )
                    else:
                        expansion_events = (
                            atomic_runtime.admit_agent_boundary_expansion(
                                iteration=iteration,
                                input_dir=input_dir,
                                leaves=current_leaf_index,
                                leaf_ids=boundary_leaf_ids,
                                reason=boundary_reason,
                                evaluation_role=evaluation_role,
                            )
                        )
                        for event in expansion_events:
                            print(f"[dynamic-boundary] {event}", flush=True)

            # Same-iteration Candidate validation is nested inside phase 3 but
            # reported separately. Excluding it here keeps the phase totals
            # additive and prevents actor evaluation time from being mistaken
            # for Evolve/controller overhead.
            phase3_seconds = time.monotonic() - _phase3_start
            _iter_timing["evolve_min"] = round(
                max(0.0, phase3_seconds - _phase3_validation_seconds) / 60,
                1,
            )
            _iter_timing["total_min"] = round((time.monotonic() - _iter_start) / 60, 1)

            # Update scores with timing and paired validation info.
            update_iteration_scores(exp_dir, config, iteration, pass_rate, n_pass, n_total, job_dir,
                                    n_exception=stats["n_exception"],
                                    stats=stats,
                                    timing=_iter_timing,
                                    evaluation_role=evaluation_role,
                                    paired_validation=validation_outcome)

            checkpoint_and_run_periodic_full_evaluation(
                config=config,
                exp_dir=exp_dir,
                workspace_dir=workspace_dir,
                agent_config_filename=agent_config_filename,
                iteration=iteration,
                pass_rate=pass_rate,
                evaluation_role=evaluation_role,
                policy=periodic_full_policy,
                atomic_runtime=atomic_runtime,
                task_scheduler=task_scheduler,
            )

            # Reporting only. Acceptance, rollback, and boundary logic never
            # read this ledger, so token observability cannot affect evolution.
            try:
                from token_accounting import collect_iteration_token_usage

                token_summary = collect_iteration_token_usage(
                    config=config,
                    exp_dir=exp_dir,
                    iteration_dir=iteration_dir,
                    iteration=iteration,
                )
                print(
                    f"[tokens] cumulative="
                    f"{token_summary['totals']['total_tokens']:,} "
                    f"records={token_summary['record_count']}",
                    flush=True,
                )
            except Exception as token_exc:
                print(
                    f"[tokens] collection failed (experiment continues): "
                    f"{token_exc}",
                    flush=True,
                )

            _timing_parts = []
            for phase_name, phase_key in [
                ("eval", "eval_min"),
                ("evidence", "evidence_min"),
                ("evolve", "evolve_min"),
                ("validation", "validation_min"),
            ]:
                if phase_key in _iter_timing:
                    _timing_parts.append(f"{phase_name}={_iter_timing[phase_key]:.0f}m")
            _timing_str = f" [{', '.join(_timing_parts)}, total={_iter_timing['total_min']:.0f}m]"

            if k > 1:
                pass_at_k_data = stats.get("pass_at_k", {})
                pass_at_rates = pass_at_k_data.get("pass_at", {}) if pass_at_k_data else {}
                pak_str = " | ".join(f"pass@{i}={pass_at_rates[i]:.1%}" for i in sorted(pass_at_rates)) if pass_at_rates else ""
                print(f"\n[done] Iteration {iteration} complete, pass rate: {pass_rate:.1%} | {pak_str}{_timing_str}")
            else:
                print(f"\n[done] Iteration {iteration} complete, pass rate: {pass_rate:.1%}{_timing_str}")

    except ExperimentTimeoutError as e:
        elapsed = (time.monotonic() - experiment_start) / 60
        print(f"\n{'='*60}")
        print(f"  Experiment timeout! Ran for {elapsed:.1f} min")
        print(f"  {e}")
        print(f"{'='*60}\n")

    # Final summary
    scores_path = exp_dir / "iteration_scores.yaml"
    if scores_path.exists():
        with open(scores_path, encoding="utf-8") as f:
            scores_data = yaml.safe_load(f) or {}
        scores = scores_data.get("scores", [])
        if scores:
            last = scores[-1]
            best = max(scores, key=lambda s: s.get("pass_rate", 0))
            last_pak = last.get("pass_at", {})
            best_pak = best.get("pass_at", {})
            if last_pak:
                last_pak_str = " | ".join(f"pass@{i}={last_pak[i]:.1%}" if isinstance(i, int) else f"pass@{i}={last_pak[i]:.1%}" for i in sorted(last_pak, key=lambda x: int(x)))
                best_pak_str = " | ".join(f"pass@{i}={best_pak[i]:.1%}" if isinstance(i, int) else f"pass@{i}={best_pak[i]:.1%}" for i in sorted(best_pak, key=lambda x: int(x))) if best_pak else ""
                print(
                    f"\n[summary] iterations={len(scores)}; last batch {last_pak_str}; "
                    f"peak batch {best_pak_str} at iteration {best.get('iteration', '?')}"
                )
            else:
                print(
                    f"\n[summary] iterations={len(scores)}; "
                    f"last batch={last.get('pass_rate', 0):.1%}; "
                    f"peak batch={best.get('pass_rate', 0):.1%} "
                    f"at iteration {best.get('iteration', '?')}"
                )
    history_path = exp_dir / "evolution_history.md"
    if history_path.exists():
        print(f"\nEvolution history: {history_path}")

    git_log = subprocess.run(
        ["git", "log", "--oneline"],
        cwd=workspace_dir, capture_output=True, text=True,
    )
    if git_log.stdout:
        print("\nWorkspace git history:")
        print(git_log.stdout)


def run_batch(config_paths: list[str]) -> None:
    """Launch multiple experiments in batch, each in an independent tmux session."""
    for config_path in config_paths:
        config = load_config(config_path)
        meta_name = config.get("_meta", {}).get("_name", Path(config_path).stem)
        session_name = f"ahe-{meta_name}"

        cmd = f"cd {PROJECT_DIR} && python evolve.py --config {Path(config_path).resolve()}"
        tmux_cmd = ["tmux", "new-session", "-d", "-s", session_name, cmd]

        print(f"[batch] Launching experiment '{meta_name}' -> tmux session '{session_name}'")
        subprocess.run(tmux_cmd, check=True)

    print(f"\n[batch] Launched {len(config_paths)} experiments")
    print("[batch] View: tmux ls")
    print("[batch] Attach: tmux attach -t <session_name>")


def _initial_boundary_selection_enabled(config: dict) -> bool:
    if config.get("_selection_probe_worker", False) or config.get(
        "_free_initial_boundary_worker", False
    ):
        return False
    boundary = (
        (config.get("evolution_control", {}) or {}).get("dynamic_boundary", {})
        or {}
    )
    initial = boundary.get("initial_boundary", {}) or {}
    selection = initial.get("selection", {}) or {}
    strategy = str(
        selection.get("strategy", "free_diff_attribution")
    ).strip().lower()
    return (
        bool(boundary.get("enabled", False))
        and str(initial.get("mode", "random")).strip().lower() == "selected"
        and (
            strategy == "free_diff_attribution"
            or int(selection.get("wave_size", 1)) > 1
        )
    )


def _selection_worker_config(
    config: dict,
    *,
    probe_unit_id: str,
    worker_name: str,
) -> dict:
    worker = copy.deepcopy(config)
    worker["_selection_probe_worker"] = True
    worker["evolution_control"].setdefault("stability", {}).update(
        {"acceptance_mode": "gated", "max_independent_hypotheses": 1}
    )
    worker["max_iterations"] = 1
    worker.setdefault("_meta", {})["_name"] = worker_name
    dynamic = worker["evolution_control"]["dynamic_boundary"]
    selection = dynamic["initial_boundary"].setdefault("selection", {})
    selection.update(
        {
            "wave_size": 1,
            "probe_task_count": 4,
            "probe_unit_ids": [probe_unit_id],
            "exploration_target_fraction": 1.0,
            "exploration_max_stream_batches": 1,
        }
    )
    # A worker only produces one discarded admission probe. It must not run
    # formal checkpoint evaluation after that probe.
    worker.setdefault("evolution_control", {}).setdefault(
        "periodic_full_evaluation", {}
    )["enabled"] = False
    return worker


def _free_selection_worker_config(
    config: dict,
    *,
    pre_iteration: int,
    probe_task_count: int,
    worker_name: str,
    blocked_leaf_ids: list[str] | None = None,
    leaf_schema: dict[str, AtomicLeaf] | None = None,
    soft_frontier_leaf_ids: list[str] | None = None,
    visited_leaf_ids: list[str] | None = None,
    visit_counts: dict[str, int] | None = None,
    permanently_locked_leaf_ids: list[str] | None = None,
    visit_capped_leaf_ids: list[str] | None = None,
    max_modifications_per_leaf: int = 2,
) -> dict:
    """Build one isolated full-open atomic exploration worker from H0."""
    worker = copy.deepcopy(config)
    blocked = sorted(set(blocked_leaf_ids or []))
    schema = leaf_schema or {}
    evolvable = sorted(
        leaf_id
        for leaf_id, leaf in schema.items()
        if leaf.mutability == LeafMutability.EVOLVABLE
    )
    eligible = sorted(set(evolvable) - set(blocked))
    read_only_paths = _fully_retired_file_paths(
        schema,
        set(blocked),
    )
    worker["_free_initial_boundary_worker"] = {
        "selection_protocol_version": 5,
        "pre_iteration": pre_iteration,
        "probe_key": f"free-pre-iteration-{pre_iteration:03d}",
        "probe_task_count": probe_task_count,
        # Eligibility and coverage are controller-owned. The query exposes a
        # concise audit view, while atomic_leaves.json exposes every eligible
        # leaf rather than a probe-specific B_t.
        "blocked_leaf_ids": blocked,
        "read_only_paths": read_only_paths,
        "editable_leaf_ids": eligible,
        "soft_frontier_leaf_ids": list(soft_frontier_leaf_ids or []),
        "visited_leaf_ids": sorted(set(visited_leaf_ids or [])),
        "visit_counts": {
            str(leaf_id): int(count)
            for leaf_id, count in sorted((visit_counts or {}).items())
        },
        "permanently_locked_leaf_ids": sorted(
            set(permanently_locked_leaf_ids or [])
        ),
        "visit_capped_leaf_ids": sorted(set(visit_capped_leaf_ids or [])),
        "leaf_universe_count": len(evolvable),
        "max_modifications_per_leaf": int(max_modifications_per_leaf),
    }
    worker["max_iterations"] = 1
    worker.setdefault("_meta", {})["_name"] = worker_name

    # Keep Champion/Challenger validation and post-hoc semantic attribution,
    # while disabling the formal dynamic boundary during discovery.
    control = worker.setdefault("evolution_control", {})
    dynamic = control.setdefault("dynamic_boundary", {})
    dynamic["enabled"] = False
    dynamic["initial_boundary"] = {"mode": "random"}
    stability = control.setdefault("stability", {})
    stability.update(
        {
            "enabled": True,
            "acceptance_mode": "gated",
            "max_independent_hypotheses": 1,
            "probation_windows": 1,
            "max_leaf_changes": None,
            "require_leaf_targets": False,
            "auto_rollback": True,
        }
    )
    control.setdefault("periodic_full_evaluation", {})["enabled"] = False

    # Use a dedicated prompt because formal evolution's skill describes B_t.
    # Atomic inspection/edit tools remain available; the inventory contains
    # the complete non-retired evolvable universe for this probe.
    base_agent = yaml.safe_load(
        (EVOLVE_AGENT_DIR / "evolve_agent.yaml").read_text(encoding="utf-8")
    ) or {}
    free_tools = [
        item for item in base_agent.get("tools", []) or [] if isinstance(item, dict)
    ]
    evolve_patch = copy.deepcopy(worker.get("evolve_agent", {}) or {})
    evolve_patch.update(
        {
            "system_prompt": "./evolve_free_selection_prompt.md",
            "tools": free_tools,
            "skills": [],
        }
    )
    worker["evolve_agent"] = evolve_patch
    return worker


def _fully_retired_file_paths(
    leaf_schema: dict[str, AtomicLeaf],
    blocked_leaf_ids: set[str],
) -> list[str]:
    """Map fully retired files to a model-readable read-only view.

    A file is masked only when every evolvable region indexed in that file is
    retired. Partially retired files remain visible and writable through the
    ordinary tools, with exact region enforcement handled by the tool guard.
    """
    leaves_by_path: dict[str, set[str]] = {}
    for leaf_id, leaf in leaf_schema.items():
        path = str(leaf.locator.path or "").strip()
        if not path or leaf.mutability != LeafMutability.EVOLVABLE:
            continue
        leaves_by_path.setdefault(path, set()).add(str(leaf_id))
    return sorted(
        path
        for path, leaf_ids in leaves_by_path.items()
        if leaf_ids and leaf_ids <= blocked_leaf_ids
    )


def _strict_parallel_selection_summary(
    worker_records: list[dict],
) -> tuple[list[str], list[str], dict[str, dict]]:
    """Aggregate isolated probes using the preregistered strict B0 protocol."""
    qualified: set[str] = set()
    permanently_locked: set[str] = set()
    probe_outcomes: dict[str, dict] = {}
    for record in worker_records:
        unit_id = str(record["probe_unit_id"])
        outcome = dict(
            ((record.get("selection", {}) or {}).get("probe_unit_outcomes", {}) or {}).get(
                unit_id, {}
            )
            or {}
        )
        probe_outcomes[unit_id] = outcome
        member_leaf_ids = {
            str(leaf_id) for leaf_id in record.get("member_leaf_ids", []) or []
        }
        raw_delta = outcome.get("global_delta")
        try:
            delta = float(raw_delta) if raw_delta is not None else None
        except (TypeError, ValueError):
            delta = None
        if (
            outcome.get("status") == "champion"
            and outcome.get("outcome") == "positive"
            and delta is not None
            and delta > 0.0
        ):
            qualified.update(member_leaf_ids)
        if outcome.get("outcome") in {"hard_error", "invalid"}:
            permanently_locked.update(member_leaf_ids)
    return (
        sorted(qualified),
        sorted(permanently_locked),
        probe_outcomes,
    )


def _compact_selection_stats(raw: dict | None) -> dict:
    raw = raw or {}
    return {
        key: raw.get(key)
        for key in (
            "pass_rate",
            "n_pass",
            "n_fail",
            "n_exception",
            "n_total",
        )
        if raw.get(key) is not None
    }


def _free_selection_worker_outcome(
    worker_dir: Path,
    *,
    pre_iteration: int,
    evolvable_leaf_ids: set[str],
) -> dict:
    """Read one isolated worker and attribute its actual diff after validation."""
    control_path = worker_dir / "evolution_control.json"
    if not control_path.is_file():
        raise RuntimeError(
            f"Free-selection worker has no controller state: {control_path}"
        )
    control = json.loads(control_path.read_text(encoding="utf-8"))
    candidates = [
        value
        for value in (control.get("candidates", {}) or {}).values()
        if int(value.get("source_iteration", 0)) == 1
    ]
    if len(candidates) > 1:
        raise RuntimeError(
            f"Free-selection worker produced multiple candidates: {worker_dir}"
        )

    schedule_path = worker_dir / "task_schedule.json"
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    reservation = (schedule.get("reservations", {}) or {}).get("1", {}) or {}
    task_ids = [str(item) for item in reservation.get("task_ids", []) or []]
    input_workspace = worker_dir / "runs/iteration_001/input/workspace"
    if not input_workspace.is_dir():
        raise RuntimeError(
            f"Free-selection worker has no immutable H0 snapshot: {input_workspace}"
        )
    token_summary_path = worker_dir / "token_usage_summary.json"
    if not token_summary_path.is_file():
        raise RuntimeError(
            "Free-selection worker has no token usage summary: "
            f"{token_summary_path}"
        )
    token_summary = json.loads(
        token_summary_path.read_text(encoding="utf-8")
    )

    validation_path = worker_dir / "runs/iteration_001/validation/result.json"
    validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.is_file()
        else {}
    )
    baseline_stats = validation.get("baseline_stats", {}) or {}
    validation_stats = validation.get("validation_stats", {}) or {}
    common = {
        "pre_iteration": pre_iteration,
        "task_ids": task_ids,
        "baseline": _compact_selection_stats(baseline_stats),
        "challenger": _compact_selection_stats(validation_stats),
        "h0_fingerprint": workspace_fingerprint(input_workspace),
        "token_usage_summary_path": str(token_summary_path.resolve()),
        "token_totals": token_summary.get("totals", {}) or {},
        "controller_path": str(control_path.resolve()),
        "validation_path": (
            str(validation_path.resolve()) if validation_path.is_file() else None
        ),
    }

    candidate = candidates[0] if candidates else None
    if candidate is None:
        return common | {
            "candidate_id": None,
            "candidate_status": "none",
            "outcome": "no_change",
            "global_delta": None,
            "changed_leaf_ids": [],
            "non_evolvable_change_ids": [],
            "mapping_complete": True,
            "candidate_crashed": False,
            "harness_load_failure": False,
            "invalid_modification": False,
        }

    candidate_leaf_ids = {
        str(item) for item in candidate.get("leaf_ids", []) or []
    }
    changed_leaf_ids = candidate_leaf_ids & evolvable_leaf_ids
    non_evolvable = candidate_leaf_ids - evolvable_leaf_ids
    observations = list(candidate.get("observations", []) or [])
    latest = observations[-1] if observations else {}
    raw_delta = latest.get("global_delta")
    if raw_delta is None and baseline_stats and validation_stats:
        raw_delta = float(validation_stats.get("pass_rate", 0.0)) - float(
            baseline_stats.get("pass_rate", 0.0)
        )
    try:
        delta = None if raw_delta is None else float(raw_delta)
    except (TypeError, ValueError):
        delta = None
    baseline_results = candidate.get("baseline_task_results", {}) or {}
    candidate_crashed = bool(
        latest
        and baseline_results
        and int(latest.get("exception_count", 0)) >= len(baseline_results)
        and int(candidate.get("baseline_exception_count", 0))
        < len(baseline_results)
    )
    harness_load_failure = bool(latest.get("harness_load_failure", False))
    status = str(candidate.get("status", "unknown"))
    rejection_reason = str(candidate.get("rejection_reason") or "")
    retired_region_rejected = rejection_reason.startswith(
        RETIRED_CHANGE_REJECTION_PREFIX
    )
    invalid_modification = not observations and not retired_region_rejected and status in {
        "rejected",
        "rolled_back",
    }
    hard_error = candidate_crashed or harness_load_failure or invalid_modification
    if retired_region_rejected:
        outcome = "retired_region_rejected"
    elif hard_error:
        outcome = "hard_error"
    elif status == "champion" and delta is not None and delta > 0.0:
        outcome = "positive"
    elif delta is not None and delta < 0.0:
        outcome = "negative"
    elif delta == 0.0:
        outcome = "neutral"
    else:
        outcome = "rejected"

    return common | {
        "candidate_id": candidate.get("candidate_id"),
        "candidate_status": status,
        "outcome": outcome,
        "global_delta": delta,
        "changed_leaf_ids": sorted(changed_leaf_ids),
        "non_evolvable_change_ids": sorted(non_evolvable),
        "mapping_complete": bool(candidate_leaf_ids),
        "candidate_crashed": candidate_crashed,
        "harness_load_failure": harness_load_failure,
        "harness_load_failure_reason": latest.get(
            "harness_load_failure_reason"
        ),
        "invalid_modification": invalid_modification,
        "retired_region_rejected": retired_region_rejected,
        "rejection_reason": rejection_reason or None,
        "baseline": _compact_selection_stats(
            baseline_stats
            or {
                "pass_rate": candidate.get("baseline_pass_rate"),
                "n_exception": candidate.get("baseline_exception_count"),
                "n_total": len(baseline_results),
            }
        ),
        "challenger": _compact_selection_stats(
            validation_stats
            or ({"pass_rate": latest.get("pass_rate")} if latest else {})
        ),
    }


def _validate_parallel_selection_artifact(payload: dict) -> None:
    """Reject stale or incomplete B0 artifacts before replaying them."""
    selection = payload.get("selection", {}) or {}
    coverage = payload.get("coverage", {}) or {}
    criteria = selection.get("criteria", {}) or {}
    if criteria.get("selection_strategy") == "free_diff_attribution":
        _validate_free_selection_artifact(payload)
        return
    if criteria.get("paired_global_delta") != "> 0":
        raise RuntimeError(
            "Selected B0 artifact does not use strict paired_global_delta > 0"
        )
    untested_units = coverage.get("untested_probe_unit_ids", []) or []
    untested_leaves = coverage.get("untested_leaf_ids", []) or []
    if untested_units or untested_leaves:
        raise RuntimeError(
            "Selected B0 artifact is incomplete: untested probe units/leaves remain"
        )
    qualified = {
        str(leaf_id)
        for leaf_id in selection.get("qualified_leaf_ids", []) or []
    }
    if not qualified:
        raise RuntimeError(
            "Selected initial-boundary selection failure: no leaf produced "
            "paired_global_delta > 0"
        )
    permanently_locked = {
        str(leaf_id)
        for leaf_id in selection.get("permanently_locked_leaf_ids", []) or []
    }
    outcomes = selection.get("probe_unit_outcomes", {}) or {}
    tested_units = {
        str(unit_id)
        for unit_id in coverage.get("tested_probe_unit_ids", []) or []
    }
    if set(outcomes) != tested_units:
        raise RuntimeError(
            "Selected B0 artifact probe outcomes do not match tested units"
        )
    strict_qualified: set[str] = set()
    for unit_id, outcome in outcomes.items():
        outcome = outcome or {}
        members = {
            str(leaf_id) for leaf_id in outcome.get("member_leaf_ids", []) or []
        }
        if outcome.get("outcome") == "positive":
            raw_delta = outcome.get("global_delta")
            try:
                delta = float(raw_delta)
            except (TypeError, ValueError):
                delta = 0.0
            if outcome.get("status") != "champion" or delta <= 0.0:
                raise RuntimeError(
                    f"Selected B0 artifact has non-positive qualified unit: {unit_id}"
                )
            strict_qualified.update(members)
        if (
            outcome.get("outcome") in {"hard_error", "invalid"}
            and not members.issubset(permanently_locked)
        ):
            raise RuntimeError(
                f"Selected B0 artifact failed to permanently lock hard-error unit: {unit_id}"
            )
    if qualified != strict_qualified:
        raise RuntimeError(
            "Selected B0 artifact qualified leaves do not match strict-positive units"
        )


def _run_free_initial_boundary_selection(
    config: dict,
    config_path: str,
    *,
    experiment_name: str | None,
) -> tuple[dict, str]:
    """Run budgeted free exploration and select B0 from post-hoc diff groups."""
    if experiment_name:
        parent_name = experiment_name
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
        meta_name = config.get("_meta", {}).get("_name", "selected-boundary")
        parent_name = f"{timestamp}__{meta_name}"
    parent_dir = create_experiment_dir(
        config, config_path, experiment_name=parent_name
    )
    artifact_path = parent_dir / "initial_boundary_selection.json"
    selection_root = parent_dir / "selection"
    selection_root.mkdir(parents=True, exist_ok=True)

    source_dir = resolve_source_dir(config)
    leaves = build_fixed_leaf_schema(source_dir)
    evolvable = {
        leaf_id
        for leaf_id, leaf in leaves.items()
        if leaf.mutability == LeafMutability.EVOLVABLE
    }
    dynamic = config["evolution_control"]["dynamic_boundary"]
    selection = dynamic["initial_boundary"].get("selection", {}) or {}
    seed = str((dynamic.get("seed", {}) or {}).get("random_seed", "0"))
    pre_iterations = int(selection.get("pre_iterations", 25))
    parallelism = int(selection.get("parallelism", 1))
    probe_task_count = int(selection.get("probe_task_count", 4))
    max_modifications_per_leaf = int(
        selection.get("max_modifications_per_leaf", 2)
    )
    soft_frontier_size = max(1, int(selection.get("frontier_size", 3)))
    preselected_retired_leaf_ids = {
        str(item)
        for item in selection.get("preselected_retired_leaf_ids", []) or []
    }
    unknown_preselected = preselected_retired_leaf_ids - evolvable
    if unknown_preselected:
        raise ValueError(
            "Free selected-boundary protocol preselects unknown or frozen leaves: "
            + ", ".join(sorted(unknown_preselected))
        )
    if preselected_retired_leaf_ids:
        raise ValueError(
            "Selected-boundary discovery cannot preselect or pre-retire B0 "
            "leaves; admission requires actual diff evidence"
        )
    stop_when_all_leaves_visited = bool(
        selection.get("stop_when_all_leaves_visited", True)
    )
    resume = selection.get("resume", {}) or {}
    resume_source_dir_raw = str(resume.get("source_experiment_dir", "")).strip()
    resume_completed = int(resume.get("completed_pre_iterations", 0) or 0)
    if bool(resume_source_dir_raw) != bool(resume_completed):
        raise ValueError(
            "Free selected-boundary resume requires both "
            "source_experiment_dir and completed_pre_iterations"
        )
    if resume_completed < 0 or resume_completed >= pre_iterations:
        raise ValueError(
            "Free selected-boundary resume completed_pre_iterations must be "
            f"between 1 and {pre_iterations - 1}"
        )
    if (
        pre_iterations < 1
        or parallelism != 1
        or probe_task_count != 4
        or max_modifications_per_leaf != 2
        or not stop_when_all_leaves_visited
    ):
        raise ValueError(
            "Free selected-boundary protocol requires a positive probe budget, "
            "parallelism=1, "
            "probe_task_count=4, "
            "max_modifications_per_leaf=2, and "
            "stop_when_all_leaves_visited=true"
        )

    worker_records: list[dict] = []
    early_terminated = False
    if not artifact_path.exists():
        config_dir = selection_root / "configs"
        log_dir = selection_root / "logs"
        config_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        if resume_completed:
            resume_source_dir = Path(resume_source_dir_raw).expanduser().resolve()
            if resume_source_dir == parent_dir.resolve():
                raise ValueError(
                    "Free selected-boundary resume source must differ from the "
                    "new experiment directory"
                )
            source_selection_root = resume_source_dir / "selection"
            for ordinal in range(1, resume_completed + 1):
                source_config_path = (
                    source_selection_root
                    / "configs"
                    / f"pre_iteration_{ordinal:03d}.yaml"
                )
                source_log_path = (
                    source_selection_root
                    / "logs"
                    / f"pre_iteration_{ordinal:03d}.log"
                )
                source_worker_dir = (
                    EXPERIMENTS_DIR
                    / f"{resume_source_dir.name}__free_pre_{ordinal:03d}"
                )
                if not source_config_path.is_file() or not source_log_path.is_file():
                    raise RuntimeError(
                        "Free-selection resume source is missing the completed "
                        f"pre-iteration {ordinal} config or log"
                    )
                source_worker_config = yaml.safe_load(
                    source_config_path.read_text(encoding="utf-8")
                ) or {}
                source_worker_meta = (
                    source_worker_config.get("_free_initial_boundary_worker", {})
                    or {}
                )
                if not {
                    "editable_leaf_ids",
                    "soft_frontier_leaf_ids",
                    "visited_leaf_ids",
                    "visit_counts",
                }.issubset(source_worker_meta):
                    raise RuntimeError(
                        "Free-selection resume source predates the full-open "
                        "atomic exploration protocol and cannot be mixed into "
                        f"pre-iteration {ordinal}"
                    )
                if int(source_worker_meta.get("pre_iteration", 0)) != ordinal:
                    raise RuntimeError(
                        "Free-selection resume source has a mismatched worker "
                        f"ordinal at pre-iteration {ordinal}"
                    )
                if (
                    source_worker_meta.get("selection_protocol_version") != 5
                    or source_worker_meta.get("max_modifications_per_leaf")
                    != max_modifications_per_leaf
                ):
                    raise RuntimeError(
                        "Free-selection resume source uses a different admission "
                        "or visit-cap protocol; start fresh or replay its completed "
                        "legacy artifact without reinterpreting old outcomes"
                    )
                if int(source_worker_meta.get("probe_task_count", 0)) != probe_task_count:
                    raise RuntimeError(
                        "Free-selection resume source uses a different probe task "
                        f"count at pre-iteration {ordinal}"
                    )
                outcome = _free_selection_worker_outcome(
                    source_worker_dir,
                    pre_iteration=ordinal,
                    evolvable_leaf_ids=evolvable,
                )
                worker_records.append(
                    {
                        "pre_iteration": ordinal,
                        "experiment_dir": str(source_worker_dir.resolve()),
                        "config_path": str(source_config_path.resolve()),
                        "log_path": str(source_log_path.resolve()),
                        "task_schedule_path": str(
                            (source_worker_dir / "task_schedule.json").resolve()
                        ),
                        "blocked_leaf_ids_at_launch": sorted(
                            {
                                str(item)
                                for item in source_worker_meta.get(
                                    "blocked_leaf_ids", []
                                )
                                or []
                            }
                        ),
                        "editable_leaf_ids_at_launch": sorted(
                            {
                                str(item)
                                for item in source_worker_meta.get(
                                    "editable_leaf_ids", []
                                )
                                or []
                            }
                        ),
                        "soft_frontier_leaf_ids_at_launch": list(
                            source_worker_meta.get(
                                "soft_frontier_leaf_ids", []
                            )
                            or []
                        ),
                        "resumed_from_source": True,
                        "outcome": outcome,
                    }
                )
            resume_progress = _free_selection_progress(
                worker_records,
                max_modifications_per_leaf=max_modifications_per_leaf,
                preselected_retired_leaf_ids=preselected_retired_leaf_ids,
            )
            print(
                "[initial-boundary] resumed completed pre-iterations "
                f"1-{resume_completed} from {resume_source_dir}; "
                f"visited={len(resume_progress['visited_leaf_ids'])}/"
                f"{len(evolvable)}, retired="
                f"{len(resume_progress['blocked_leaf_ids'])}, remaining="
                f"{pre_iterations - resume_completed}",
                flush=True,
            )

        for ordinal in range(len(worker_records) + 1, pre_iterations + 1):
            progress_before_iteration = _free_selection_progress(
                worker_records,
                max_modifications_per_leaf=max_modifications_per_leaf,
                preselected_retired_leaf_ids=preselected_retired_leaf_ids,
            )
            blocked_leaf_ids = list(
                progress_before_iteration["blocked_leaf_ids"]
            )
            if set(progress_before_iteration["visited_leaf_ids"]) == evolvable:
                early_terminated = True
                break
            soft_frontier = _soft_frontier_leaf_ids(
                evolvable,
                visited_leaf_ids=progress_before_iteration["visited_leaf_ids"],
                blocked_leaf_ids=blocked_leaf_ids,
                seed=seed,
                frontier_size=soft_frontier_size,
            )
            print(
                "[initial-boundary] launching serial free-exploration "
                f"pre-iteration {ordinal}/{pre_iterations}",
                flush=True,
            )
            worker_name = f"{parent_name}__free_pre_{ordinal:03d}"
            worker_dir = EXPERIMENTS_DIR / worker_name
            if worker_dir.exists():
                raise RuntimeError(
                    "Free-selection worker directory already exists without "
                    f"a completed parent artifact: {worker_dir}"
                )
            worker_config = _free_selection_worker_config(
                config,
                pre_iteration=ordinal,
                probe_task_count=probe_task_count,
                worker_name=worker_name,
                blocked_leaf_ids=blocked_leaf_ids,
                leaf_schema=leaves,
                soft_frontier_leaf_ids=soft_frontier,
                visited_leaf_ids=progress_before_iteration["visited_leaf_ids"],
                visit_counts=progress_before_iteration["visit_counts"],
                permanently_locked_leaf_ids=progress_before_iteration[
                    "permanently_locked_leaf_ids"
                ],
                visit_capped_leaf_ids=progress_before_iteration[
                    "visit_capped_leaf_ids"
                ],
                max_modifications_per_leaf=max_modifications_per_leaf,
            )
            worker_config_path = config_dir / f"pre_iteration_{ordinal:03d}.yaml"
            worker_config_path.write_text(
                yaml.safe_dump(
                    worker_config,
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )
            worker_log_path = log_dir / f"pre_iteration_{ordinal:03d}.log"
            with worker_log_path.open("w", encoding="utf-8") as worker_log:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--config",
                        str(worker_config_path),
                        "--experiment",
                        worker_name,
                    ],
                    cwd=PROJECT_DIR,
                    stdout=worker_log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                return_code = process.wait()
            if return_code:
                raise RuntimeError(
                    "Serial free initial-boundary selection failed: "
                    f"pre-iteration {ordinal} exited {return_code}; "
                    f"log={worker_log_path}"
                )
            try:
                outcome = _free_selection_worker_outcome(
                    worker_dir,
                    pre_iteration=ordinal,
                    evolvable_leaf_ids=evolvable,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Serial free initial-boundary selection failed: "
                    f"pre-iteration {ordinal} could not be attributed: "
                    f"{type(exc).__name__}: {exc}; log={worker_log_path}"
                ) from exc
            worker_records.append(
                {
                    "pre_iteration": ordinal,
                    "experiment_dir": str(worker_dir.resolve()),
                    "config_path": str(worker_config_path.resolve()),
                    "log_path": str(worker_log_path.resolve()),
                    "task_schedule_path": str(
                        (worker_dir / "task_schedule.json").resolve()
                    ),
                    "blocked_leaf_ids_at_launch": blocked_leaf_ids,
                    "editable_leaf_ids_at_launch": sorted(
                        evolvable - set(blocked_leaf_ids)
                    ),
                    "soft_frontier_leaf_ids_at_launch": soft_frontier,
                    "outcome": outcome,
                }
            )
            progress_after_iteration = _free_selection_progress(
                worker_records,
                max_modifications_per_leaf=max_modifications_per_leaf,
                preselected_retired_leaf_ids=preselected_retired_leaf_ids,
            )
            print(
                "[initial-boundary] serial pre-iteration complete: "
                f"visited={len(progress_after_iteration['visited_leaf_ids'])}/"
                f"{len(evolvable)}, retired="
                f"{len(progress_after_iteration['blocked_leaf_ids'])}",
                flush=True,
            )
            if set(progress_after_iteration["visited_leaf_ids"]) == evolvable:
                early_terminated = len(worker_records) < pre_iterations
                break

        qualified, permanently_locked, outcomes = _free_selection_summary(
            worker_records,
            prequalified_leaf_ids=preselected_retired_leaf_ids,
        )
        progress = _free_selection_progress(
            worker_records,
            max_modifications_per_leaf=max_modifications_per_leaf,
            preselected_retired_leaf_ids=preselected_retired_leaf_ids,
        )
        touched = set(progress["visited_leaf_ids"])
        untouched = evolvable - touched
        # Unobserved atoms remain frozen at the probe cap. A later boundary
        # review may propose admission; lack of coverage is not a permanent lock.
        completed_pre_iterations = len(worker_records)
        skipped_pre_iteration_ids = list(
            range(completed_pre_iterations + 1, pre_iterations + 1)
        )
        token_fields = {
            field
            for outcome in outcomes.values()
            for field in (outcome.get("token_totals", {}) or {})
        }
        selection_token_totals = {
            field: sum(
                int((outcome.get("token_totals", {}) or {}).get(field, 0) or 0)
                for outcome in outcomes.values()
            )
            for field in sorted(token_fields)
        }
        artifact = {
            "schema_version": 6,
            "from_phase": "serial_free_exploration_selection",
            "to_phase": "harness_evolution",
            "selection": {
                "qualified_leaf_ids": qualified,
                "excluded_leaf_ids": sorted(evolvable - set(qualified)),
                "permanently_locked_leaf_ids": permanently_locked,
                "pre_iteration_outcomes": outcomes,
                "criteria": {
                    "selection_strategy": "free_diff_attribution",
                    "attribution_method": "post_hoc_atomic_diff",
                    "attribution_scope": "whole_candidate_change_set",
                    "full_leaf_coverage_required": False,
                    "uncovered_leaf_policy": "frozen",
                    "all_eligible_leaves_writable_per_probe": True,
                    "frontier_is_write_boundary": False,
                    "soft_frontier_size": soft_frontier_size,
                    "paired_global_delta": ">= 0",
                    "positive_candidate_must_be_champion": True,
                    "hard_error_permanently_locks_changed_leaves": True,
                    "hard_error_overrides_nonnegative_attribution": True,
                    "hard_error_retired_from_next_pre_iteration": True,
                    "validated_outcomes_visit_cap": True,
                    "max_modifications_per_leaf": max_modifications_per_leaf,
                    "preselected_retired_leaf_ids": sorted(
                        preselected_retired_leaf_ids
                    ),
                    "visit_cap_applies_from_next_pre_iteration": True,
                    "qualified_leaves_remain_selectable_until_visit_cap": True,
                    "stop_when_all_leaves_visited": True,
                    "probe_harness_retained": False,
                    "pre_iterations": pre_iterations,
                    "tasks_per_pre_iteration": probe_task_count,
                    "execution_mode": "serial",
                    "worker_concurrency": parallelism,
                    "random_seed": seed,
                    "resume_source_experiment_dir": (
                        str(Path(resume_source_dir_raw).expanduser().resolve())
                        if resume_completed
                        else None
                    ),
                    "resume_completed_pre_iterations": resume_completed,
                    "new_pre_iterations_run": completed_pre_iterations
                    - resume_completed,
                },
            },
            "coverage": {
                "pre_iterations_requested": pre_iterations,
                "pre_iterations_completed": completed_pre_iterations,
                "untested_pre_iteration_ids": [],
                "skipped_pre_iteration_ids": skipped_pre_iteration_ids,
                "early_terminated": early_terminated,
                "early_termination_reason": (
                    "all_leaves_visited" if early_terminated else None
                ),
                "leaf_universe_count": len(evolvable),
                "leaf_universe_ids": sorted(evolvable),
                "touched_leaf_ids": sorted(touched),
                "untouched_leaf_ids": sorted(untouched),
                "selection_visit_counts": progress["visit_counts"],
                "visit_capped_leaf_ids": progress["visit_capped_leaf_ids"],
                "selection_retired_leaf_ids": progress["blocked_leaf_ids"],
            },
            "selection_token_usage": {
                "formal_iteration": 0,
                "worker_count": len(worker_records),
                "totals": selection_token_totals,
                "summary_paths": [
                    outcome["token_usage_summary_path"]
                    for outcome in outcomes.values()
                ],
            },
            "workers": sorted(
                worker_records, key=lambda item: int(item["pre_iteration"])
            ),
        }
        temporary = artifact_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(artifact_path)
        _validate_parallel_selection_artifact(artifact)
        print(
            "[initial-boundary] free selection complete: "
            f"qualified={len(qualified)}, permanently_locked="
            f"{len(permanently_locked)}, pre_iterations="
            f"{len(worker_records)}/{pre_iterations}",
            flush=True,
        )
    else:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        _validate_parallel_selection_artifact(artifact)
        print(
            f"[initial-boundary] reusing completed artifact: {artifact_path}",
            flush=True,
        )

    replay = copy.deepcopy(config)
    replay.pop("_free_initial_boundary_worker", None)
    replay_boundary = replay["evolution_control"]["dynamic_boundary"]
    replay_boundary["initial_boundary"] = {
        "mode": "replay",
        "replay_artifact": str(artifact_path.resolve()),
    }
    return replay, parent_name


def _run_leaf_probe_initial_boundary_selection(
    config: dict,
    config_path: str,
    *,
    experiment_name: str | None,
) -> tuple[dict, str]:
    """Run isolated leaf probes in five-worker waves, then return replay config."""
    if experiment_name:
        parent_name = experiment_name
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
        meta_name = config.get("_meta", {}).get("_name", "selected-boundary")
        parent_name = f"{timestamp}__{meta_name}"
    parent_dir = create_experiment_dir(
        config, config_path, experiment_name=parent_name
    )
    artifact_path = parent_dir / "initial_boundary_selection.json"
    selection_root = parent_dir / "selection"
    selection_root.mkdir(parents=True, exist_ok=True)

    source_dir = resolve_source_dir(config)
    # Workers create a fixed schema before initializing their controller.  The
    # parent must enumerate that same universe: creation leaves change probe
    # grouping (notably $.tools becomes part of probe_unit:tool_creation).
    leaves = build_fixed_leaf_schema(source_dir)
    evolvable = {
        leaf_id
        for leaf_id, leaf in leaves.items()
        if leaf.mutability == LeafMutability.EVOLVABLE
    }
    dynamic = config["evolution_control"]["dynamic_boundary"]
    selection = dynamic["initial_boundary"].get("selection", {}) or {}
    seed = str((dynamic.get("seed", {}) or {}).get("random_seed", "0"))
    units = build_probe_units(leaves, seed=seed)
    wave_size = int(selection.get("wave_size", 5))
    probe_task_count = int(selection.get("probe_task_count", 4))
    resume = selection.get("resume", {}) or {}
    resume_source_dir_raw = str(resume.get("source_experiment_dir", "")).strip()
    resume_completed = int(resume.get("completed_probe_units", 0) or 0)
    if bool(resume_source_dir_raw) != bool(resume_completed):
        raise ValueError(
            "Parallel selected-boundary resume requires both "
            "source_experiment_dir and completed_probe_units"
        )
    if resume_completed < 0 or resume_completed >= len(units):
        raise ValueError(
            "Parallel selected-boundary resume completed_probe_units must be "
            f"between 1 and {len(units) - 1}"
        )
    if wave_size != 5 or probe_task_count != 4:
        raise ValueError(
            "Parallel selected-boundary protocol requires wave_size=5 and "
            "probe_task_count=4"
        )

    worker_records: list[dict] = []
    if not artifact_path.exists():
        config_dir = selection_root / "configs"
        log_dir = selection_root / "logs"
        config_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        if resume_completed:
            resume_source_dir = Path(resume_source_dir_raw).expanduser().resolve()
            if resume_source_dir == parent_dir.resolve():
                raise ValueError(
                    "Parallel selected-boundary resume source must differ from "
                    "the new experiment directory"
                )
            for ordinal in range(1, resume_completed + 1):
                unit = units[ordinal - 1]
                source_worker_dir = (
                    EXPERIMENTS_DIR
                    / f"{resume_source_dir.name}__probe_{ordinal:03d}"
                )
                worker_artifact = (
                    source_worker_dir / "initial_boundary_selection.json"
                )
                if not worker_artifact.is_file():
                    raise RuntimeError(
                        "Parallel selection resume source is missing completed "
                        f"probe {ordinal}: {worker_artifact}"
                    )
                payload = json.loads(worker_artifact.read_text(encoding="utf-8"))
                coverage = payload.get("coverage", {}) or {}
                tested_units = {
                    str(item)
                    for item in coverage.get("tested_probe_unit_ids", []) or []
                }
                tested_leaves = {
                    str(item)
                    for item in coverage.get("tested_leaf_ids", []) or []
                }
                unit_outcomes = (
                    (payload.get("selection", {}) or {}).get(
                        "probe_unit_outcomes", {}
                    )
                    or {}
                )
                if (
                    tested_units != {unit.unit_id}
                    or tested_leaves != set(unit.member_leaf_ids)
                    or set(unit_outcomes) != {unit.unit_id}
                    or coverage.get("untested_probe_unit_ids")
                    or coverage.get("untested_leaf_ids")
                ):
                    raise RuntimeError(
                        "Parallel selection resume artifact does not match "
                        f"expected probe unit {unit.unit_id}: {worker_artifact}"
                    )
                worker_records.append(
                    {
                        "probe_unit_id": unit.unit_id,
                        "primary_leaf_id": unit.primary_leaf_id,
                        "member_leaf_ids": list(unit.member_leaf_ids),
                        "experiment_dir": str(source_worker_dir.resolve()),
                        "artifact_path": str(worker_artifact.resolve()),
                        "task_schedule_path": str(
                            (source_worker_dir / "task_schedule.json").resolve()
                        ),
                        "resumed_from_source": True,
                        "selection": payload.get("selection", {}),
                    }
                )
            print(
                "[initial-boundary] resumed completed probe units "
                f"1-{resume_completed} from {resume_source_dir}; remaining="
                f"{len(units) - resume_completed}",
                flush=True,
            )

        for wave_start in range(len(worker_records), len(units), wave_size):
            wave = units[wave_start : wave_start + wave_size]
            processes: list[tuple[Any, Any, Any, Path, str]] = []
            print(
                "[initial-boundary] launching wave "
                f"{wave_start // wave_size + 1}: {len(wave)} isolated leaves",
                flush=True,
            )
            for offset, unit in enumerate(wave):
                ordinal = wave_start + offset + 1
                worker_name = f"{parent_name}__probe_{ordinal:03d}"
                worker_config = _selection_worker_config(
                    config,
                    probe_unit_id=unit.unit_id,
                    worker_name=worker_name,
                )
                worker_config_path = config_dir / f"probe_{ordinal:03d}.yaml"
                worker_config_path.write_text(
                    yaml.safe_dump(
                        worker_config,
                        sort_keys=False,
                        allow_unicode=True,
                    ),
                    encoding="utf-8",
                )
                worker_log_path = log_dir / f"probe_{ordinal:03d}.log"
                worker_log = worker_log_path.open("w", encoding="utf-8")
                process = subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--config",
                        str(worker_config_path),
                        "--experiment",
                        worker_name,
                    ],
                    cwd=PROJECT_DIR,
                    stdout=worker_log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                processes.append(
                    (process, worker_log, unit, worker_log_path, worker_name)
                )
            failures: list[str] = []
            for process, worker_log, unit, worker_log_path, worker_name in processes:
                return_code = process.wait()
                worker_log.close()
                if return_code:
                    failures.append(
                        f"{unit.unit_id} exited {return_code}; log={worker_log_path}"
                    )
                    continue
                worker_artifact = (
                    EXPERIMENTS_DIR / worker_name / "initial_boundary_selection.json"
                )
                if not worker_artifact.is_file():
                    failures.append(
                        f"{unit.unit_id} produced no selection artifact; "
                        f"log={worker_log_path}"
                    )
                    continue
                payload = json.loads(worker_artifact.read_text(encoding="utf-8"))
                worker_records.append(
                    {
                        "probe_unit_id": unit.unit_id,
                        "primary_leaf_id": unit.primary_leaf_id,
                        "member_leaf_ids": list(unit.member_leaf_ids),
                        "experiment_dir": str((EXPERIMENTS_DIR / worker_name).resolve()),
                        "artifact_path": str(worker_artifact.resolve()),
                        "task_schedule_path": str(
                            (EXPERIMENTS_DIR / worker_name / "task_schedule.json").resolve()
                        ),
                        "selection": payload.get("selection", {}),
                    }
                )
            if failures:
                raise RuntimeError(
                    "Parallel initial-boundary selection wave failed:\n"
                    + "\n".join(failures)
                )

        qualified, permanently_locked, probe_outcomes = (
            _strict_parallel_selection_summary(worker_records)
        )
        if not qualified:
            raise RuntimeError(
                "Selected initial-boundary selection failure: no leaf produced "
                "paired_global_delta > 0"
            )
        artifact = {
            "from_phase": "parallel_boundary_selection",
            "to_phase": "harness_evolution",
            "selection": {
                "qualified_leaf_ids": qualified,
                "excluded_leaf_ids": sorted(evolvable - set(qualified)),
                "permanently_locked_leaf_ids": permanently_locked,
                "probe_unit_outcomes": probe_outcomes,
                "criteria": {
                    "paired_global_delta": "> 0",
                    "probe_harness_retained": False,
                    "candidate_crash_permanently_locks_unit": True,
                    "hard_error_permanently_locks_unit": True,
                    "tasks_per_leaf": probe_task_count,
                    "parallel_leaves_per_wave": wave_size,
                    "random_seed": seed,
                    "resume_source_experiment_dir": (
                        str(Path(resume_source_dir_raw).expanduser().resolve())
                        if resume_completed
                        else None
                    ),
                    "resume_completed_probe_units": resume_completed,
                    "new_probe_units_run": len(units) - resume_completed,
                },
            },
            "coverage": {
                "universe_count": len(evolvable),
                "probe_unit_count": len(units),
                "tested_probe_unit_ids": [unit.unit_id for unit in units],
                "untested_probe_unit_ids": [],
                "tested_leaf_ids": sorted(evolvable),
                "untested_leaf_ids": [],
            },
            "workers": worker_records,
        }
        temporary = artifact_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(artifact_path)
        _validate_parallel_selection_artifact(artifact)
        print(
            "[initial-boundary] selection complete: "
            f"qualified={len(qualified)}, permanently_locked="
            f"{len(permanently_locked)}, total_units={len(units)}",
            flush=True,
        )
    else:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        _validate_parallel_selection_artifact(artifact)
        print(
            f"[initial-boundary] reusing completed artifact: {artifact_path}",
            flush=True,
        )

    replay = copy.deepcopy(config)
    replay.pop("_selection_probe_worker", None)
    replay_boundary = replay["evolution_control"]["dynamic_boundary"]
    replay_boundary["initial_boundary"] = {
        "mode": "replay",
        "replay_artifact": str(artifact_path.resolve()),
    }
    return replay, parent_name


def run_initial_boundary_selection(
    config: dict,
    config_path: str,
    *,
    experiment_name: str | None,
) -> tuple[dict, str]:
    selection = (
        config["evolution_control"]["dynamic_boundary"]["initial_boundary"].get(
            "selection", {}
        )
        or {}
    )
    strategy = str(
        selection.get("strategy", "free_diff_attribution")
    ).strip().lower()
    if strategy == "free_diff_attribution":
        return _run_free_initial_boundary_selection(
            config,
            config_path,
            experiment_name=experiment_name,
        )
    if strategy != "leaf_probe":
        raise ValueError(
            "initial_boundary.selection.strategy must be leaf_probe or "
            "free_diff_attribution"
        )
    return _run_leaf_probe_initial_boundary_selection(
        config,
        config_path,
        experiment_name=experiment_name,
    )


def main():
    parser = argparse.ArgumentParser(description="Agentic Harness Engineering Automated Evolution Evaluation System")
    parser.add_argument(
        "--config", default=None,
        help="Config file path (base.yaml or overlay file with _base)",
    )
    parser.add_argument(
        "--batch", nargs="*", default=None,
        help="Batch mode: pass a directory or multiple overlay files, each experiment runs in an independent tmux session",
    )
    parser.add_argument(
        "--experiment", type=str, default=None,
        help="Resume existing experiment (pass directory name under experiments/)",
    )
    parser.add_argument(
        "--start-iteration", type=int, default=1,
        help="Start from which iteration (for resuming interrupted runs)",
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Skip evaluation, use latest job results (for debugging)",
    )
    args = parser.parse_args()

    # --batch mode
    if args.batch is not None:
        paths = args.batch
        if not paths:
            paths = [str(PROJECT_DIR / "configs" / "experiments")]

        config_files = []
        for p in paths:
            p = Path(p)
            if p.is_dir():
                config_files.extend(sorted(p.glob("*.yaml")))
            else:
                config_files.append(p)

        if not config_files:
            print("[batch] No config files found")
            sys.exit(1)

        run_batch([str(f) for f in config_files])
        return

    # Single experiment mode
    if not args.config:
        parser.error("Single experiment mode requires --config argument")
    config = load_config(args.config)
    experiment_name = args.experiment
    if _initial_boundary_selection_enabled(config):
        if args.start_iteration != 1 or args.skip_eval:
            parser.error(
                "Initial-boundary selection must start at iteration 1 "
                "without --skip-eval"
            )
        config, experiment_name = run_initial_boundary_selection(
            config,
            args.config,
            experiment_name=experiment_name,
        )
    run_single_experiment(
        config=config,
        config_path=args.config,
        experiment_name=experiment_name,
        start_iteration=args.start_iteration,
        skip_eval=args.skip_eval,
    )


if __name__ == "__main__":
    main()
