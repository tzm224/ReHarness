"""Write a new reflection or revise an earlier one using its archived source."""

import time

import litellm
from hermit.adapter.templates.reharness.reharness_core import bank as rh_bank
from hermit.agent.evolver.methods.reharness import prompts as rh_prompts
from hermit.agent.evolver.methods.reharness.evolver import extract_field

from ...usage import build_usage_event_from_response
from ..utils.token_budget import count_tokens
from .trajectory_archive import Trajectory


class ReflectionLearner:
    """Learning methods share the host system's memory bank, budgets and usage recorder."""

    def _revise(
        self, target: rh_bank.Reflection, current: Trajectory
    ) -> tuple[str | None, dict]:
        record = (
            self.records[target.step] if 0 <= target.step < len(self.records) else {}
        )
        ref = record.get("trajectory")
        if not ref or record.get("memory_id") != target.id:
            return None, {"calls": 0, "error": "source trajectory unavailable"}
        try:
            source = Trajectory.read(self.archive_root, ref)
        except (OSError, KeyError, ValueError) as exc:
            return None, {
                "calls": 0,
                "source_path": ref.get("source_path"),
                "error": f"source trajectory unavailable: {exc}",
            }

        def revision_input(old, new):
            return rh_prompts.revision_input(
                f"memory-{target.step + 1}", target.reflection, old, new
            )

        def compact_revision():
            old, old_count = source.compact_view()
            new, new_count = current.compact_view()
            return revision_input(old, new), old_count + new_count

        text, meta = self._chat(
            rh_prompts.REVISION,
            revision_input(source.text, current.text),
            "revised_reflection",
            "revision",
            compact_revision,
        )
        meta["source_path"] = ref["source_path"]
        return text, meta

    def _reflect(
        self, current: Trajectory, demonstrations: list[str]
    ) -> tuple[str | None, dict]:
        def compact_write():
            text, count = current.compact_view()
            return rh_prompts.reflection_input(text, demonstrations), count

        return self._chat(
            rh_prompts.REFLECTION,
            rh_prompts.reflection_input(current.text, demonstrations),
            "reflection",
            "reflection",
            compact_write,
        )

    def _chat(
        self, system: str, user: str, key: str, role: str, compact_user=None
    ) -> tuple[str | None, dict]:
        """Generate a reflection using the existing JSON parser, then enforce its storage limit."""
        limit = self.max_reflection_chars
        if limit is not None:
            system += f"\n\nKeep the {key} body within {limit} characters. Preserve evidence and applicability."
            if role == "revision":
                system += (
                    " Integrate changes and remove redundant or obsolete statements."
                )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        meta = {
            "calls": 0,
            "attempts": [],
            "draft_chars": None,
            "final_chars": None,
            "stored": False,
        }
        budget = self.max_tokens
        reminder = False
        while True:
            choice = self._learner_reply(
                messages, budget, role, "generate", meta, compact_user
            )
            if choice is None:
                return None, meta
            meta["finish_reason"] = choice.finish_reason
            if choice.finish_reason == "length":
                if budget == self.learner_overflow_max_tokens:
                    meta["error"] = (
                        "learner output truncated at maximum configured budget"
                    )
                    return None, meta
                budget = self.learner_overflow_max_tokens
                meta["note"] = "the reply was cut off at max_tokens"
                continue
            content = choice.message.content or ""
            draft, how = extract_field(content, key)
            if draft is not None:
                if reminder:
                    how = f"{how} after a reminder"
                elif "note" in meta:
                    how = f"{how} after a larger budget"
                meta["parse"] = how
                break
            if reminder:
                draft = content.rsplit("</think>", 1)[-1].strip()
                if draft.startswith("```"):
                    draft = draft.strip("`").removeprefix("json").strip()
                if not draft or draft.startswith("{"):
                    meta["error"] = "no parseable learner answer"
                    return None, meta
                meta["parse"] = "raw text (no JSON after reminder)"
                break
            reminder = True
            messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f'Return only JSON exactly as {{"{key}":"..."}}.',
                },
            ]

        draft = draft.strip()
        meta["draft_chars"] = len(draft)
        if limit is None or len(draft) <= limit:
            meta["final_chars"] = len(draft)
            return draft, meta

        prompt = (
            f"Shorten the supplied reflection to at most {limit} characters in its original language. "
            "Keep the actions and outcomes, concrete supporting evidence, applicability, exceptions, "
            "and any decisive recovery step. Keep meaningful numbers, names, negations and uncertainty. "
            "Remove repetition and irrelevant background. Use only facts in the draft. "
            "Return only the shortened reflection body."
        )
        choice = self._learner_reply(
            [{"role": "system", "content": prompt}, {"role": "user", "content": draft}],
            self.max_tokens,
            role,
            "compress",
            meta,
        )
        if choice is not None:
            text = (choice.message.content or "").rsplit("</think>", 1)[-1].strip()
            meta["final_chars"] = len(text)
            if choice.finish_reason == "stop" and text and len(text) <= limit:
                return text, meta
            meta["error"] = (
                "compressed reflection incomplete, empty or over character limit"
            )
        meta["rejected_draft"] = draft
        return None, meta

    def _learner_reply(
        self,
        messages: list[dict[str, str]],
        budget: int,
        role: str,
        phase: str,
        meta: dict,
        compact_user=None,
        *,
        provider_overflow=False,
    ):
        """Account for every provider response and distinguish transport failures from length cutoffs."""

        def input_tokens(request):
            try:
                return litellm.token_counter(model=self.learner_model, messages=request)
            except Exception:
                return (
                    sum(
                        4 + count_tokens(self.learner_model, m["content"])
                        for m in request
                    )
                    + 3
                )

        full_tokens = input_tokens(messages)
        needed = full_tokens + budget
        view, abbreviated = "full", 0
        compare = (
            self.learner_prompt_view == "auto"
            or needed > self.learner_context_tokens
            or provider_overflow
        )
        if compact_user is not None and compare:
            body, count = compact_user()
            if count:
                candidate = [
                    messages[0],
                    {"role": "user", "content": body},
                    *messages[2:],
                ]
                candidate_tokens = input_tokens(candidate)
                if candidate_tokens < full_tokens:
                    messages, needed = candidate, candidate_tokens + budget
                    view, abbreviated = "compact", count
        context = {
            "view": view,
            "estimated_full_input_tokens": full_tokens,
            "estimated_input_tokens": needed - budget,
            "context_tokens": self.learner_context_tokens,
            "saved_input_tokens": full_tokens - (needed - budget),
            "abbreviated_prompts": abbreviated,
            "output_budget": budget,
            "over_by_tokens": max(0, needed - self.learner_context_tokens),
        }
        meta.setdefault("context_checks", []).append({"phase": phase, **context})
        if needed > self.learner_context_tokens:
            meta["error"] = "learner request exceeds context window"
            return None
        kwargs = {
            "model": self.learner_model,
            "messages": messages,
            "max_tokens": budget,
        }
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        for retry in range(self.learner_retries + 1):
            attempt = {
                "phase": phase,
                "max_tokens": budget,
                "finish_reason": None,
                "output_tokens": None,
            }
            meta["attempts"].append(attempt)
            try:
                response = litellm.completion(**kwargs)
            except Exception as exc:
                attempt["error"] = f"{type(exc).__name__}: {exc}"[:300]
                if (
                    isinstance(exc, litellm.ContextWindowExceededError)
                    and not compare
                    and compact_user
                ):
                    body, count = compact_user()
                    if (
                        count
                        and input_tokens(
                            [
                                messages[0],
                                {"role": "user", "content": body},
                                *messages[2:],
                            ]
                        )
                        < full_tokens
                    ):
                        meta["context_checks"][-1]["provider_rejected_full"] = True
                        return self._learner_reply(
                            messages,
                            budget,
                            role,
                            phase,
                            meta,
                            compact_user,
                            provider_overflow=True,
                        )
                if (
                    isinstance(exc, litellm.ContextWindowExceededError)
                    or retry == self.learner_retries
                ):
                    meta["error"] = attempt["error"]
                    return None
                time.sleep(min(60.0, 4.0 * (2**retry)))
                continue
            event = build_usage_event_from_response(
                model=self.learner_model,
                response=response,
                call_type="completion",
                metadata={"reharness": role, "phase": phase},
            )
            self._record(event, role)
            choice = response.choices[0]
            attempt.update(
                finish_reason=choice.finish_reason,
                output_tokens=event.output_tokens,
                reasoning_tokens=event.reasoning_tokens,
            )
            meta["calls"] += 1
            return choice
