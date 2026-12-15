"""Server-owned RCA investigation presets bounded by administrator ceilings."""

import json
import os

from loghawk import config

DEFAULT_MODE = config.LH_RCA_DEFAULT_MODE
LIMIT_KEYS = (
    "MAX_MODEL_TURNS", "MAX_DISCOVERY_CALLS", "MAX_EXECUTION_REQUESTS", "MAX_RAG_SEARCHES",
    "MAX_RAW_CORRELATION_CALLS",
)


def _mode_values(mode: str, defaults: tuple[int, ...]) -> tuple[int, ...]:
    name = f"LH_RCA_{mode.upper()}_MODE"
    raw = os.getenv(name, "").strip()
    if not raw:
        return defaults
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON.") from exc
    if not isinstance(values, dict) or set(values) != set(LIMIT_KEYS):
        raise ValueError(f"{name} must contain exactly: {', '.join(LIMIT_KEYS)}.")
    if any(type(values[key]) is not int or values[key] < 1 for key in LIMIT_KEYS):
        raise ValueError(f"{name} limits must be positive integers.")
    return tuple(values[key] for key in LIMIT_KEYS)


_PRESETS = {
    "quality": {
        "label": "Quality",
        "description": "Explore more evidence and alternative explanations.",
        "values": _mode_values("quality", (15, 10, 10, 5, 4)),
    },
    "balanced": {
        "label": "Balanced",
        "description": "Moderate investigation depth and resource usage.",
        "values": _mode_values("balanced", (8, 4, 4, 2, 2)),
    },
    "performance": {
        "label": "Performance",
        "description": "Focus on supplied evidence and a few additional checks.",
        "values": _mode_values("performance", (5, 2, 2, 1, 1)),
    },
}


def resolve_profile(mode: str | None = None) -> dict:
    """Resolve a named web preset, or preserve configured limits for older clients."""
    ceilings = {key: getattr(config, "LH_LLM_TOOL_" + key) for key in LIMIT_KEYS}
    if mode is None:
        return {"mode": "configured", "limits": ceilings}
    if not isinstance(mode, str) or mode not in _PRESETS:
        raise ValueError("RCA mode must be quality, balanced or performance")
    preset = dict(zip(LIMIT_KEYS, _PRESETS[mode]["values"]))
    return {"mode": mode, "limits": {key: min(preset[key], ceilings[key]) for key in LIMIT_KEYS}}


def available_models() -> dict:
    """Return the explicitly configured RCA model choices and their default."""
    models = list(config.LH_LLM_TOOL_MODEL_LIST)
    default_model = models[0] if models else config.LH_LLM_TOOL_MODEL
    return {"models": models, "default_model": default_model}


def resolve_model(model: str | None = None) -> str:
    """Resolve a request model, restricting selection to the configured allowlist."""
    choices = available_models()
    if model is None:
        return choices["default_model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("RCA model must be a non-empty configured model name.")
    selected = model.strip()
    if choices["models"] and selected in choices["models"]:
        return selected
    if not choices["models"] and selected == config.LH_LLM_TOOL_MODEL:
        return selected
    raise ValueError("Selected RCA model is not configured in LH_LLM_TOOL_MODEL_LIST.")


def available_reasoning_models() -> dict:
    """Return the configured reasoning-model choices and their default."""
    models = list(config.LH_LLM_REASONING_MODEL_LIST)
    default_model = models[0] if models else config.LH_LLM_REASONING_MODEL
    return {"reasoning_models": models, "default_reasoning_model": default_model}


def resolve_reasoning_model(model: str | None = None) -> str:
    """Resolve a reasoning model, restricting selection to its configured allowlist."""
    choices = available_reasoning_models()
    if model is None:
        return choices["default_reasoning_model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Reasoning model must be a non-empty configured model name.")
    selected = model.strip()
    if choices["reasoning_models"] and selected in choices["reasoning_models"]:
        return selected
    if not choices["reasoning_models"] and selected == config.LH_LLM_REASONING_MODEL:
        return selected
    raise ValueError("Selected reasoning model is not configured in LH_LLM_REASONING_MODEL_LIST.")


def available_rawlog_correlation_models() -> dict:
    """Return the configured raw-log models and the first configured default."""
    models = list(config.LH_LLM_RAWLOG_CORRELATION_MODEL_LIST)
    default_model = models[0] if models else config.LH_LLM_RAWLOG_CORRELATION_MODEL
    return {"rawlog_correlation_models": models,
            "default_rawlog_correlation_model": default_model}


def resolve_rawlog_correlation_model(model: str | None = None) -> str:
    """Restrict a raw-log model selection to the configured choices."""
    choices = available_rawlog_correlation_models()
    if model is None:
        return choices["default_rawlog_correlation_model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Raw-log correlation model must be a non-empty configured model name.")
    selected = model.strip()
    allowed = choices["rawlog_correlation_models"] or [choices["default_rawlog_correlation_model"]]
    if selected not in allowed:
        raise ValueError(
            "Selected raw-log correlation model is not configured in "
            "LH_LLM_RAWLOG_CORRELATION_MODEL_LIST."
        )
    return selected


def available_profiles() -> dict:
    """Expose effective limits and the three model choices for the Web UI."""
    profiles = []
    for mode, preset in _PRESETS.items():
        resolved = resolve_profile(mode)
        preset_limits = dict(zip(LIMIT_KEYS, preset["values"]))
        profiles.append({
            **resolved, "label": preset["label"], "description": preset["description"],
            "preset_limits": preset_limits,
            "limited_by_configuration": resolved["limits"] != preset_limits,
        })
    return {"default_mode": DEFAULT_MODE, "profiles": profiles,
            "max_selected_skills": config.LH_SKILLS_MAX_SELECTED,
            **available_models(), **available_reasoning_models(),
            **available_rawlog_correlation_models()}
