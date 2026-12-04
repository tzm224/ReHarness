import json
from types import SimpleNamespace

import litellm
import pytest

from src.registry import get_system_class
from src.systems.reharness import learner as learner_module
from src.systems.reharness import system as rh


@pytest.fixture(autouse=True)
def isolate_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def learner(monkeypatch, replies, **params):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs.copy())
        content, finish = next(script)
        if isinstance(content, Exception):
            raise content
        message = SimpleNamespace(content=content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish)]
        )

    script = iter(replies)
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(
        learner_module,
        "build_usage_event_from_response",
        lambda **kwargs: SimpleNamespace(
            output_tokens=7, reasoning_tokens=3, cost_usd=0.1
        ),
    )
    system = get_system_class("reharness")(
        embedding_model=None, reward_feedback=False, learner_retries=0, **params
    )
    return system, calls


def answer(text, key="reflection"):
    return json.dumps({key: text}), "stop"


def learn(system, key, retrieved=()):
    instance = rh._Instance(key, len(system.records), "task", retrieved=list(retrieved))
    system._learn(instance, "score=1")


def test_cutoff_then_compress(monkeypatch, tmp_path):
    system, calls = learner(
        monkeypatch,
        [("partial", "length"), answer("证据和条件"), ("条件", "stop")],
        max_reflection_chars=2,
        log_dir=str(tmp_path),
    )
    learn(system, "first")
    assert [c["max_tokens"] for c in calls] == [131072, 262144, 131072]
    assert all(c["model"] == system.learner_model for c in calls)
    assert calls[-1]["messages"][-1]["content"] == "证据和条件"
    assert "2" in calls[0]["messages"][0]["content"]
    assert system.bank[0].reflection == "条件"
    write = json.loads(next(tmp_path.glob("*.jsonl")).read_text())["write"]
    assert (write["draft_chars"], write["final_chars"], write["stored"]) == (5, 2, True)
    assert [
        (a["phase"], a["finish_reason"], a["output_tokens"]) for a in write["attempts"]
    ] == [
        ("generate", "length", 7),
        ("generate", "stop", 7),
        ("compress", "stop", 7),
    ]
    assert system.usage["reflection"]["calls"] == 3


@pytest.mark.parametrize(
    "compression",
    [
        ("too long", "stop"),
        ("ab", "length"),
        ("", "stop"),
        (RuntimeError("offline"), None),
    ],
)
def test_failed_compression_keeps_old_and_skips_write(
    monkeypatch, tmp_path, compression
):
    system, calls = learner(
        monkeypatch,
        [
            answer("ok"),
            answer("oversized revision", "revised_reflection"),
            compression,
            answer("oversized write"),
            compression,
        ],
        max_reflection_chars=2,
        log_dir=str(tmp_path),
    )
    learn(system, "first")
    learn(system, "next", [{"id": "first", "rank": 1, "score": 1.0}])
    assert [r.reflection for r in system.bank] == ["ok"]
    assert not system.bank[0].revisions
    assert len(calls) == 5
    record = json.loads(next(tmp_path.glob("*.jsonl")).read_text().splitlines()[-1])
    for op, original in [
        (record["revisions"][0], "oversized revision"),
        (record["write"], "oversized write"),
    ]:
        assert op["stored"] is False and op["error"]
        assert op["rejected_draft"] == original


def test_compressed_revision_used_as_demo(monkeypatch):
    system, calls = learner(
        monkeypatch,
        [
            answer("old"),
            answer("long revision", "revised_reflection"),
            ("new", "stop"),
            answer("ok"),
        ],
        max_reflection_chars=3,
    )
    learn(system, "first")
    learn(system, "second", [{"id": "first", "rank": 1, "score": 1.0}])
    assert [r.reflection for r in system.bank] == ["new", "ok"]
    assert "new" in calls[-1]["messages"][1]["content"]
    assert system.records[-1]["revisions"][0]["stored"]


def test_no_cap_and_custom_generation_budget(monkeypatch):
    system, calls = learner(
        monkeypatch,
        [("partial", "length"), answer("x" * 7000)],
        max_tokens=123,
        learner_overflow_max_tokens=456,
        max_reflection_chars=None,
    )
    learn(system, "first")
    assert [c["max_tokens"] for c in calls] == [123, 456]
    assert len(system.bank[0].reflection) == 7000
    assert system.get_run_artifacts()["max_reflection_chars"] is None


@pytest.mark.parametrize("mode", ["topk_raw", "full_raw"])
def test_raw_bypasses_limits(monkeypatch, mode):
    system, calls = learner(monkeypatch, [], mode=mode, max_reflection_chars=1)
    learn(system, "first")
    assert len(system.bank[0].reflection) > 1 and calls == []


def test_two_cutoffs_leave_bank_empty(monkeypatch):
    system, calls = learner(
        monkeypatch, [("partial", "length"), ("partial again", "length")]
    )
    learn(system, "first")
    assert len(calls) == 2
    assert not system.bank
    assert system.records[-1]["write"]["stored"] is False
    assert system.records[-1]["write"]["error"]


@pytest.mark.parametrize("method", ["no_revision", "no_demonstrations"])
def test_ablations_share_cap(monkeypatch, method):
    system, calls = learner(
        monkeypatch,
        [answer("too long"), ("ok", "stop")],
        mode=method,
        max_reflection_chars=2,
    )
    learn(system, "first")
    assert len(calls) == 2
    assert system.bank[0].reflection == "ok"
