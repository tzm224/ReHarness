"""CL-Bench entry point for ReHarness.

respond() retrieves memories on the first turn and submits the next action.
observe() captures the result. When the instance ends, _learn() archives
the trajectory, revises the retrieved reflections and writes a new one.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from hermit.adapter.templates.reharness.reharness_core import bank as rh_bank
from hermit.adapter.templates.reharness.reharness_core import render as rh_render
from hermit.adapter.templates.reharness.reharness_core import retrieval as rh_retrieval
from hermit.agent.evolver.methods.reharness import trajectory as rh_trajectory
from hermit.agent.evolver.methods.reharness.evolver import indel_distance

from ...errors import ProviderRefusalError
from ...interface import (
    ContinualLearningSystem,
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ...registry import register_system
from ...usage import build_usage_event, build_usage_event_from_response
from ..utils import completion_with_structured_output
from ..utils.token_budget import resolve_context_token_limit
from .clbench_runtime import (
    EMBEDDING_USAGE_MODEL,
    install_outcome_hook,
    install_overflow_escalation,
    register_prices,
)
from .learner import ReflectionLearner
from .trajectory_archive import Trajectory

register_prices()

MODES = ("reharness", "no_revision", "no_demonstrations", "topk_raw", "full_raw")

# InstanceOutcome metadata that is a label of the instance, not its outcome, kept out of tau_t's [OUTCOME]: the
# opponent's strategy in poker (what the system must infer: CL-Bench never shows it), the dataset authors' difficulty
# label in database (Hermit hides it from the learner too, examples/clbench_*/utils/agent/host.py
# META_HIDDEN_METADATA), and identifiers.
HIDDEN_OUTCOME_METADATA = ("instance_id", "variant_id", "difficulty", "db_path")

# The decision agent's framing of the retrieved memory: the first paragraph of the paper's DecisionAgent prompt
# (Figure 5) and the template's ADAPTER.md. The rest of pi_D's prompt (the action format and schema) is the task's own,
# as in Hermit ("the acting pipeline owns its system prompt and action format").
DECISION_FRAME = (
    "You are DecisionAgent. The input contains ranked reflections from previous instances, followed by the current "
    "task and observations. Use what matches the current task to maximize reward."
)
FULL_RAW_FRAME = (
    "You are DecisionAgent. The input contains the trajectories of all previous instances of this stream, oldest "
    "first (their task, actions, observations, output and outcome), followed by the current task and observations. "
    "Use what matches the current task to maximize reward."
)
RAW_FRAME = (
    "You are DecisionAgent. The input contains ranked trajectories of previous instances (their task, actions, "
    "observations, output and outcome), followed by the current task and observations. Use what matches the "
    "current task to maximize reward."
)


@dataclass
class _Turn:
    prompt: str
    action: str
    observation: str = ""


@dataclass
class _Instance:
    instance_id: str
    instance_index: Optional[int]
    query: str  # x_t: the instance's first prompt
    turns: list[_Turn] = field(default_factory=list)
    retrieval_note: str = ""
    retrieved: list[dict] = field(default_factory=list)
    started: float = field(default_factory=time.time)


@register_system("reharness")
class ReHarnessSystem(ReflectionLearner, ContinualLearningSystem):
    """ReHarness on CL-Bench: retrieve before an instance, revise and reflect after it (see the module docstring)."""

    def __init__(
        self,
        model: str = "deepseek/deepseek-flash",
        learner_model: str | None = None,
        mode: str = "reharness",
        k: int = 5,
        embedding_model: str | None = "Qwen/Qwen3-Embedding-8B",
        embedding_base_url: str = "https://api.siliconflow.cn/v1",
        embedding_api_key_env: str = "SILICONFLOW_API_KEY",
        embedding_price_per_m: float = 0.039,
        reasoning_effort: str | None = None,
        trace_chars: int = 24000,
        obs_chars: int = 4000,
        max_tokens: int = 131072,
        parallel: int = 5,
        learner_retries: int = 4,
        reward_feedback: bool = True,
        decision_overflow_max_tokens: int | None = None,
        name: str | None = None,
        log_dir: str | None = None,
        learner_overflow_max_tokens: int = 262144,
        max_reflection_chars: int | None = 6000,
        learner_context_tokens: int | None = None,
        learner_prompt_view: str = "auto",
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.model = model
        self.learner_model = (
            learner_model or model
        )  # the paper: one backbone for every agent
        self.mode = mode
        self.k = int(k)
        self.embedding_model = embedding_model or None
        self.embedding_base_url = embedding_base_url
        self.embedding_api_key_env = embedding_api_key_env
        self.embedding_price_per_m = float(embedding_price_per_m)
        self.reasoning_effort = reasoning_effort or None
        self.trace_chars, self.obs_chars = int(trace_chars), int(obs_chars)
        self.max_tokens, self.parallel = int(max_tokens), max(1, int(parallel))
        self.learner_overflow_max_tokens = int(learner_overflow_max_tokens)
        if not 0 < self.max_tokens <= self.learner_overflow_max_tokens:
            raise ValueError(
                "learner budgets must satisfy 0 < max_tokens <= learner_overflow_max_tokens"
            )
        self.max_reflection_chars = (
            None if max_reflection_chars is None else int(max_reflection_chars)
        )
        if self.max_reflection_chars is not None and self.max_reflection_chars < 1:
            raise ValueError("max_reflection_chars must be positive or null")
        self.learner_retries = int(learner_retries)
        if self.learner_retries < 0:
            raise ValueError("learner_retries must be nonnegative")
        self.reward_feedback = bool(reward_feedback)
        self.decision_overflow_max_tokens = (
            int(decision_overflow_max_tokens) if decision_overflow_max_tokens else None
        )
        self._name = name or f"reharness_{mode}"
        if learner_prompt_view not in ("auto", "on_overflow"):
            raise ValueError("learner_prompt_view must be auto or on_overflow")
        self.learner_prompt_view = learner_prompt_view
        self.log_dir = log_dir
        self.learner_context_tokens = resolve_context_token_limit(
            self.learner_model, learner_context_tokens, buffer_tokens=0
        )
        if self.learner_context_tokens <= 0:
            raise ValueError("learner_context_tokens must be positive")
        self._usage_lock = threading.Lock()
        self._embedder = (
            rh_retrieval.EmbeddingClient(
                self.embedding_base_url,
                self.embedding_model,
                api_key_env=self.embedding_api_key_env,
            )
            if self.embedding_model
            else None
        )
        self.reset()
        if self.reward_feedback:
            install_outcome_hook(self)
        if self.decision_overflow_max_tokens:
            install_overflow_escalation(self)

    def reset(self) -> None:
        """A fresh stream: an empty bank h_0 (the paper resets the harness state between streams)."""
        self.bank: list[rh_bank.Reflection] = []
        self.index = {
            "k": self.k,
            "retrieval": "embedding" if self._embedder else "bm25",
            "embedding_model": self.embedding_model,
            "dim": None,
            "memory": "trajectory"
            if self.mode in ("topk_raw", "full_raw")
            else "reflection",
        }
        self.current: Optional[_Instance] = None
        self.messages: list[
            dict
        ] = []  # the decision agent's dialogue within the instance
        self.records: list[
            dict
        ] = []  # one per completed instance: what was read, revised, written
        self._pending_prompt: str | None = None
        self._seen_ids: set[str] = set()
        self._stream_tag = time.strftime("%Y%m%d%H%M%S") + "_" + uuid4().hex
        self.archive_root = (
            Path(self.log_dir or "runs/reharness-trajectories") / self._stream_tag
        ).resolve()
        self.usage: dict[str, dict] = {}  # this run's model usage by role
        self.overflow_escalations = (
            0  # decision calls asked again with a larger output cap
        )
        self._outcomes: dict[
            str, Any
        ] = {}  # instance id -> CL-Bench's InstanceOutcome (the hook's)
        self.timing = {"decision_s": 0.0, "learn_s": 0.0, "retrieve_s": 0.0}

    @property
    def name(self) -> str:
        return self._name

    def respond(self, query: Query) -> Response:
        prompt = query.prompt or "(no content)"
        if self.current is None:  # the instance's first turn
            self.current = _Instance(
                instance_id=str(query.instance_id),
                instance_index=query.instance_index,
                query=prompt,
            )
            t0 = time.time()
            self.current.retrieved = self._retrieve(prompt)
            self.timing["retrieve_s"] += time.time() - t0
            self.messages = []
        self.messages.append({"role": "user", "content": prompt})
        llm_messages = [*self._system_message(), *self.messages]
        t0 = time.time()
        try:
            action, usage_event = completion_with_structured_output(
                model=self.model,
                messages=llm_messages,
                response_schema=query.response_schema,
            )
        except ProviderRefusalError:
            # The runner handles a refusal by stepping the task with its zero-value fallback.
            from ...runtime.runner import _make_fallback_action

            fallback = _make_fallback_action(query).model_dump_json()
            self.current.turns.append(_Turn(prompt, fallback))
            raise
        except Exception as exc:
            self.current.turns.append(
                _Turn(prompt, "(no submitted action; decision call failed)")
            )
            raise RuntimeError(f"LLM call failed: {exc}") from exc
        self.timing["decision_s"] += time.time() - t0
        self._record(usage_event, "decision")
        record = action.model_dump_json()
        self.messages.append({"role": "assistant", "content": record})
        self.current.turns.append(_Turn(prompt=prompt, action=record))
        return Response(
            action=action,
            metadata={
                "system_type": "reharness",
                "mode": self.mode,
                "model": self.model,
                "bank_size": len(self.bank),
                "retrieved": [
                    {"id": r["id"], "rank": r["rank"], "score": r["score"]}
                    for r in self.current.retrieved
                ],
            },
        )

    def observe(
        self, observation: Observation, next_query: Query | None = None
    ) -> None:
        content = (observation.content or "").strip()
        if self.current is not None and self.current.turns:
            self.current.turns[-1].observation = observation.content or ""
        if not observation_marks_instance_complete(observation):
            if content:
                self.messages.append(
                    {"role": "user", "content": f"FEEDBACK: {content}"}
                )
            return
        if self.current is None:
            return
        instance, self.current, self.messages = self.current, None, []
        self._learn(
            instance,
            self._outcome_text(instance, observation.content or ""),
            started=time.time(),
        )

    def _learn(
        self, inst: _Instance, outcome: str, started: float | None = None
    ) -> None:
        started = time.time() if started is None else started
        current = Trajectory.render(inst, outcome)
        ref = current.save(self.archive_root, len(self.records) + 1)
        by_id = {r.id: r for r in self.bank}
        retrieved = [item for item in inst.retrieved if item["id"] in by_id]
        rec: dict[str, Any] = {
            "instance_id": inst.instance_id,
            "instance_index": inst.instance_index,
            "outcome_text": outcome[:2000],
            "retrieval_note": inst.retrieval_note,
            "turns": len(inst.turns),
            "query_chars": len(inst.query),
            "trajectory": ref,
            "trajectory_chars": len(current.text),
            "bank_size_before": len(self.bank),
            "retrieved": [
                {"id": i["id"], "rank": i["rank"], "score": i["score"]}
                for i in retrieved
            ],
            "revisions": [],
        }
        # Eq. 2: backward revision of every retrieved reflection, independently, with tau_t as feedback.
        if self.mode in ("reharness", "no_demonstrations") and retrieved:
            targets = [by_id[i["id"]] for i in retrieved]
            with ThreadPoolExecutor(
                max_workers=min(self.parallel, len(targets))
            ) as pool:
                results = list(pool.map(lambda r: self._revise(r, current), targets))
            for item, target, (text, meta) in zip(retrieved, targets, results):
                entry = {
                    "id": target.id,
                    "rank": item["rank"],
                    **meta,
                    "stored": bool(text and text.strip()),
                }
                if text and text.strip() and text.strip() != target.reflection.strip():
                    entry["indel_distance"] = indel_distance(target.reflection, text)
                    entry["chars_before"], entry["chars_after"] = (
                        len(target.reflection),
                        len(text),
                    )
                    target.revisions.append(
                        {
                            "by": inst.instance_id,
                            "by_source_path": ref["source_path"],
                            "rank": item["rank"],
                            "indel_distance": entry["indel_distance"],
                            "chars_before": entry["chars_before"],
                            "chars_after": entry["chars_after"],
                        }
                    )
                    target.reflection = text.strip()
                else:
                    entry["indel_distance"] = 0
                rec["revisions"].append(entry)
        # Eq. 3: forward write, with the revised reflections as demonstrations.
        if self.mode in ("topk_raw", "full_raw"):
            text, meta = (
                rh_trajectory.clip_middle(
                    self._raw_memory(inst, outcome), self.trace_chars
                ),
                {"calls": 0},
            )
        else:
            # reharness: the revised reflections; no_revision: the retrieved ones, unrevised (the forward flow only);
            # no_demonstrations: none (the paper's ablation of Eq. 3's demonstrations)
            demos = (
                []
                if self.mode == "no_demonstrations"
                else [by_id[i["id"]].reflection for i in retrieved]
            )
            text, meta = self._reflect(current, demos)
        rec["write"] = meta
        if text and text.strip():
            memory_id = (
                inst.instance_id
                if inst.instance_id not in self._seen_ids
                else f"{inst.instance_id}.t{len(self.records)}"
            )
            self._seen_ids.add(memory_id)
            vector = None
            if self._embedder and self.mode != "full_raw":
                try:
                    vector = self._embed([inst.query])[0]
                except Exception as exc:  # noqa: BLE001 - embedded again at the next retrieval
                    rec["embedding_error"] = f"{type(exc).__name__}: {exc}"[:240]
            if vector is not None and self.index["dim"] is None:
                self.index["dim"] = len(vector)
            self.bank.append(
                rh_bank.Reflection(
                    id=memory_id,
                    task=inst.instance_id,
                    step=len(self.records),
                    query=inst.query,
                    reflection=text.strip(),
                    embedding=vector,
                    model=self.embedding_model,
                    created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
            )
            if self.mode not in ("full_raw", "topk_raw"):
                meta["stored"] = True
            rec["memory_id"], rec["reflection_chars"] = memory_id, len(text.strip())
        else:
            rec["outcome"] = "no reflection written: " + str(
                meta.get("error") or "the agent returned none"
            )
        rec["bank_size_after"] = len(self.bank)
        elapsed = time.time() - started
        self.timing["learn_s"] += elapsed
        rec["learn_s"] = round(elapsed, 2)
        self.records.append(rec)
        self._dump(rec)

    def _retrieve(self, query: str) -> list[dict]:
        if not self.bank or not query.strip():
            return []
        if (
            self.mode == "full_raw"
        ):  # every prior trajectory, oldest first: no retrieval
            return [
                {"id": r.id, "task": r.task, "rank": n + 1, "score": None}
                for n, r in enumerate(self.bank)
            ]
        if not self._embedder:
            return rh_retrieval.rank(query, self.bank, self.k, self.index)
        missing = [r for r in self.bank if r.embedding is None]
        if missing:  # a write whose embedding call failed: embed it now
            try:
                for r, vector in zip(missing, self._embed([r.query for r in missing])):
                    r.embedding = vector
            except Exception as exc:  # noqa: BLE001
                self.current.retrieval_note += (
                    f"re-embedding {len(missing)} failed: {exc}"[:200] + "; "
                )
        try:
            vector = self._embed([query])[0]
        except Exception as exc:  # noqa: BLE001 - this instance falls back to BM25, recorded
            self.current.retrieval_note += (
                f"query embedding failed, BM25 for this instance: {exc}"[:240]
            )
            return rh_retrieval.rank(
                query, self.bank, self.k, {**self.index, "retrieval": "bm25"}
            )
        return rh_retrieval.rank(
            query, self.bank, self.k, self.index, query_vector=vector
        )

    def _system_message(self) -> list[dict]:
        if self.current is None or not self.current.retrieved:
            return []
        by_id = {r.id: r for r in self.bank}
        if self.mode == "full_raw":
            # Stable labels allow the provider to reuse a cached prefix across instances.
            parts = ["[PREVIOUS TRAJECTORIES, OLDEST FIRST]"] + [
                f"[TRAJECTORY {item['rank']}]\n{by_id[item['id']].reflection.strip()}"
                for item in self.current.retrieved
            ]
            return [
                {
                    "role": "system",
                    "content": FULL_RAW_FRAME + "\n\n" + "\n\n".join(parts) + "\n",
                }
            ]
        block = rh_render.ranked(self.current.retrieved, by_id, self.index["memory"])
        frame = RAW_FRAME if self.mode == "topk_raw" else DECISION_FRAME
        return [
            {
                "role": "system",
                "content": frame
                + "\n\nThe retrieved memory is supplied separately as:\n\n"
                + block,
            }
        ]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors, used = self._embedder.embed(texts)
        tokens = int(used.get("prompt_tokens") or 0)
        self._record(
            build_usage_event(
                model=EMBEDDING_USAGE_MODEL,
                input_tokens=tokens,
                output_tokens=0,
                total_tokens=tokens,
                call_type="embedding",
                provider="openai",
                metadata={
                    "reharness": "embedding",
                    "calls": used.get("calls"),
                    "cost_usd_estimate": tokens * self.embedding_price_per_m / 1e6,
                },
            ),
            "embedding",
        )
        return vectors

    def _outcome_text(self, inst: _Instance, observation: str) -> str:
        lines = [observation or "(the task reported no outcome)"]
        if not self.reward_feedback:
            return lines[0]
        outcome = self._outcomes.pop(inst.instance_id, None)
        if outcome is None:
            lines.append("reward: (not reported by the benchmark for this instance)")
            return "\n".join(lines)
        lines.append(f"reward: {outcome.reward}")
        if outcome.success is not None:
            lines.append(f"success: {outcome.success}")
        if outcome.raw_metric_name:
            lines.append(f"{outcome.raw_metric_name}: {outcome.raw_metric_value}")
        for key, value in (outcome.metadata or {}).items():
            if key in HIDDEN_OUTCOME_METADATA or value is None:
                continue
            lines.append(f"{key}: {json.dumps(value, ensure_ascii=False, default=str)}")
        return "\n".join(lines)

    def _raw_memory(self, inst: _Instance, outcome: str) -> str:
        lines, last_prompt = [], None
        for n, turn in enumerate(inst.turns):
            if n > 0 and turn.prompt and turn.prompt != last_prompt:
                lines.append(
                    f"[environment] {rh_trajectory.clip_middle(turn.prompt, self.obs_chars)}"
                )
            last_prompt = turn.prompt
            lines.append(
                f"[action] {rh_trajectory.clip_middle(turn.action, self.obs_chars)}"
            )
            if turn.observation and n < len(inst.turns) - 1:
                lines.append(
                    f"[observation] {rh_trajectory.clip_middle(turn.observation, self.obs_chars)}"
                )
        final = inst.turns[-1].action if inst.turns else "(no output)"
        return (
            f"[TASK]\n{inst.query.strip()}\n\n[TRAJECTORY]\n{chr(10).join(lines).strip() or '(none)'}\n\n"
            f"[OUTPUT]\n{final}\n\n[OUTCOME]\n{outcome or '(the task reported no outcome)'}\n"
        )

    def note_outcome(self, outcome: Any) -> None:
        """The runner's hook (install_outcome_hook): the InstanceOutcome CL-Bench scored for an instance, before
        ``observe`` sees the observation that closed it."""
        if outcome is not None:
            self._outcomes[str(outcome.instance_id)] = outcome

    def _note_overflow(self, response) -> None:
        """A decision call that overflowed the default output cap: count it, and bill the discarded reply."""
        self.overflow_escalations += 1
        try:
            self._record(
                build_usage_event_from_response(
                    model=self.model,
                    response=response,
                    call_type="completion",
                    metadata={"reharness": "decision_overflow"},
                ),
                "decision_overflow",
            )
        except Exception:  # noqa: BLE001 - accounting only
            pass

    def _record(self, event, role: str) -> None:
        """Buffer the event for the runner (its trace and cost accounting) and add it to this run's totals by role:
        decision, revision, reflection, embedding (the method's whole bill, split as the paper's token analysis)."""
        with self._usage_lock:
            self.record_usage_event(event)
            u = self.usage.setdefault(
                role,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "cached_input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "cost_usd": 0.0,
                    "unpriced_calls": 0,
                },
            )
            u["calls"] += 1
            for key in (
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_tokens",
            ):
                u[key] += int(getattr(event, key, 0) or 0)
            cost = getattr(event, "cost_usd", None)
            if cost is None and role == "embedding":
                cost = (event.metadata or {}).get("cost_usd_estimate")
            if cost is None:
                u["unpriced_calls"] += 1
            else:
                u["cost_usd"] += float(cost)

    def _log_path(self, kind: str) -> Path | None:
        if not self.log_dir:
            return None
        path = Path(self.log_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{self._name}_{self._stream_tag}_{os.getpid()}.{kind}"

    def _dump(self, rec: dict) -> None:
        """Append the instance's record (what was read, revised and written, the learner calls) and rewrite the run's
        state file: the bank's texts, the usage by role and the timing so far (a run that dies keeps its record)."""
        path = self._log_path("jsonl")
        if path is None:
            return
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        state = self._log_path("state.json")
        art = self.get_run_artifacts()
        art["bank"] = [
            {k: v for k, v in r.items() if k != "embedding"} for r in art["bank"]
        ]
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(art, ensure_ascii=False, indent=1))
        os.replace(tmp, state)

    def get_run_artifacts(self) -> dict[str, Any]:
        return {
            "artifact_type": "reharness",
            "mode": self.mode,
            "reward_feedback": self.reward_feedback,
            "decision_overflow_max_tokens": self.decision_overflow_max_tokens,
            "overflow_escalations": self.overflow_escalations,
            "model": self.model,
            "learner_model": self.learner_model,
            "max_tokens": self.max_tokens,
            "learner_overflow_max_tokens": self.learner_overflow_max_tokens,
            "max_reflection_chars": self.max_reflection_chars,
            "index": dict(self.index),
            "records": list(self.records),
            "bank": [
                {
                    **r.to_dict(),
                    "embedding": None,
                    "source_path": self.records[r.step]
                    .get("trajectory", {})
                    .get("source_path"),
                }
                for r in self.bank
            ],
            "sources_chars": {
                r["memory_id"]: r["trajectory_chars"]
                for r in self.records
                if r.get("memory_id")
            },
            "archive_root": str(self.archive_root),
            "learner_context_tokens": self.learner_context_tokens,
            "learner_prompt_view": self.learner_prompt_view,
            "usage_by_role": self.usage,
            "timing": {k: round(v, 1) for k, v in self.timing.items()},
        }
