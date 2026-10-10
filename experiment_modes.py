"""Configuration validation and Harbor dispatch for SEAMS."""
from pathlib import Path
from typing import Any, Callable

def evaluation_backend(config: dict[str, Any]) -> str:
    return str(config.get("evaluation", {}).get("backend", "harbor")).strip().lower()

def evolution_boundary(config: dict[str, Any]) -> str:
    return str(config.get("evolution_strategy", {}).get("type", "full")).strip().lower()

def rollout_k(config: dict[str, Any]) -> int:
    return int(config.get("harbor", {}).get("k", 1))

def data_source_label(config: dict[str, Any]) -> str:
    return str(config.get("dataset") or config.get("path", "unspecified"))

def augment_evaluation_stats(config, job_dir, stats):
    return stats

def validate_mode_config(config: dict[str, Any]) -> None:
    backend = evaluation_backend(config)
    boundary = evolution_boundary(config)
    same_iteration_validation = bool(
        (config.get("experiment", {}) or {}).get(
            "same_iteration_validation", False
        )
    )
    if backend != "harbor":
        raise ValueError(f"Unknown evaluation backend: {backend}")
    if boundary != "full":
        raise ValueError(f"Unknown evolution strategy type: {boundary}")
    if boundary != "full" and config.get("evolution_control", {}).get(
        "enabled", False
    ):
        raise ValueError(
            "Atomic evolution_control is only defined for the full evolution boundary"
        )
    if same_iteration_validation:
        if backend != "harbor":
            raise ValueError(
                "same_iteration_validation is only supported by the Harbor backend"
            )
        probation_windows = int(
            config.get("evolution_control", {})
            .get("stability", {})
            .get("probation_windows", 1)
        )
        if probation_windows != 1:
            raise ValueError(
                "same_iteration_validation requires stability.probation_windows=1"
            )
        schedule = (
            config.get("evaluation", {})
            .get("harbor", {})
            .get("task_schedule", {})
        )
        if not schedule:
            raise ValueError(
                "same_iteration_validation requires evaluation.harbor.task_schedule"
            )
    if bool(config.get("experiment", {}).get("require_same_model", False)):
        actor = str(config.get("llm", {}).get("model", ""))
        evolve = str(
            config.get("evolve_agent", {}).get("llm_config", {}).get("model") or actor
        )
        if actor and evolve and actor != evolve:
            raise ValueError(
                f"This experiment requires the same model for actor and evolution roles: {actor!r} != {evolve!r}"
            )


def run_configured_evaluation(config, *, project_dir, workspace_dir,
                              agent_config_filename, jobs_dir, harbor_runner):
    validate_mode_config(config)
    return harbor_runner(config, workspace_dir, agent_config_filename, jobs_dir)

def run_restricted_evolution(config, **kwargs):
    validate_mode_config(config)
    return None
