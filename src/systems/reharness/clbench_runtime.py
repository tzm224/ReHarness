"""Connect CL-Bench scoring and LiteLLM usage accounting to the system."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import litellm

if TYPE_CHECKING:
    from .system import ReHarnessSystem


DEEPSEEK_PRICES = {
    "deepseek/deepseek-flash": {
        "input_cost_per_token": 0.30e-6,
        "cache_read_input_token_cost": 0.006e-6,
        "output_cost_per_token": 1.20e-6,
    },
    "deepseek/deepseek-v4-pro": {
        "input_cost_per_token": 1.32e-6,
        "cache_read_input_token_cost": 0.044e-6,
        "output_cost_per_token": 3.96e-6,
    },
}


# USD estimates per token used in the reference implementation.
EMBEDDING_USAGE_MODEL = "openai/Qwen/Qwen3-Embedding-8B"
EMBEDDING_PRICE_PER_TOKEN = 0.039e-6


def register_prices() -> None:
    for name in (EMBEDDING_USAGE_MODEL, EMBEDDING_USAGE_MODEL.split("/", 1)[1]):
        litellm.model_cost[name] = {
            "input_cost_per_token": EMBEDDING_PRICE_PER_TOKEN,
            "output_cost_per_token": 0.0,
            "litellm_provider": "openai",
            "mode": "embedding",
        }
    for name, rates in DEEPSEEK_PRICES.items():
        entry = {
            "litellm_provider": "deepseek",
            "mode": "chat",
            "max_input_tokens": 1_000_000,
            "max_output_tokens": 384_000,
            **rates,
        }
        litellm.model_cost[name] = {**litellm.model_cost.get(name, {}), **entry}
        litellm.model_cost[name.split("/", 1)[1]] = {
            **litellm.model_cost.get(name.split("/", 1)[1], {}),
            **entry,
        }


def install_outcome_hook(system: ReHarnessSystem) -> None:
    """Capture the runner's scored outcome before the learning agent receives the closing observation."""
    _CURRENT_SYSTEM["system"] = system
    from ...runtime import runner as _runner

    if getattr(_runner, "_reharness_hook", False):
        return
    original = _runner._collect_step_outcomes

    def collect(task, step_outcome):
        system = _CURRENT_SYSTEM.get("system")
        if step_outcome is not None and system is not None:
            system.note_outcome(step_outcome)
        return original(task, step_outcome)

    _runner._collect_step_outcomes = collect
    _runner._reharness_hook = True


_CURRENT_SYSTEM: dict[str, Any] = {}


class _OverflowEscalation:
    """Retry an empty, length-limited decision once with the configured output budget."""

    def __init__(self, real, max_tokens: int, on_overflow):
        self._real, self._max_tokens, self._on_overflow = (
            real,
            int(max_tokens),
            on_overflow,
        )

    def __getattr__(self, name):
        return getattr(self._real, name)

    def completion(self, *args, **kwargs):
        response = self._real.completion(*args, **kwargs)
        if kwargs.get("max_tokens"):
            return response
        try:
            choice = response.choices[0]
            message = choice.message
            empty = not (
                getattr(message, "content", None) or ""
            ).strip() and not getattr(message, "tool_calls", None)
            overflow = empty and choice.finish_reason == "length"
        except Exception:  # noqa: BLE001 - an unexpected shape: CL-Bench's own handling decides
            return response
        if not overflow:
            return response
        self._on_overflow(response)
        return self._real.completion(
            *args, **{**kwargs, "max_tokens": self._max_tokens}
        )


def install_overflow_escalation(system: "ReHarnessSystem") -> None:
    from ..utils import structured_output as _so

    real = (
        _so.litellm._real
        if isinstance(_so.litellm, _OverflowEscalation)
        else _so.litellm
    )
    _so.litellm = _OverflowEscalation(
        real, system.decision_overflow_max_tokens, system._note_overflow
    )
