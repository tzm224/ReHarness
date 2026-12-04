import json
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from test_reharness_learner import answer, learn, learner

from src.interface import Observation, Query
from src.systems.reharness import system as rh


def test_long_source_through_respond_observe_and_disk(monkeypatch, tmp_path):
    system, calls = learner(
        monkeypatch,
        [answer("old"), answer("new", "revised_reflection"), answer("next")],
        log_dir=str(tmp_path),
    )
    monkeypatch.setattr(system, "_record", lambda *args: None)
    action = SimpleNamespace(model_dump_json=lambda: '{"action":"check"}')
    monkeypatch.setattr(
        rh, "completion_with_structured_output", lambda **kw: (action, None)
    )

    def step(key, num, prompt, observation, done):
        system.respond(Query(prompt, None, instance_id=key, instance_index=num))
        system.observe(Observation(observation, instance_complete=done), None)

    middle = "MIDDLE-SQL-ERROR"
    observation = "开头 " + "abc " * 4200 + middle + " xyz" * 4200 + " 末尾"
    step("hidden-stage-A", 0, "first question", observation, False)
    step("hidden-stage-A", 0, "another prompt", "finished", True)
    rec = system.records[0]
    path = system.archive_root / rec["trajectory"]["source_path"]
    assert (
        observation in path.read_text()
        and observation in calls[0]["messages"][1]["content"]
    )
    assert system.current is None and not hasattr(system, "sources")
    del observation
    step("hidden-stage-B", 1, "current question", "done B", True)
    prompt = calls[1]["messages"][1]["content"]
    assert (
        middle in prompt
        and "current question" in prompt
        and "hidden-stage-A" not in prompt
    )
    assert system.bank[0].reflection == "new"
    state = json.loads(next(tmp_path.glob("*.state.json")).read_text())
    assert state["bank"][0]["source_path"] == rec["trajectory"]["source_path"]
    assert Path(state["archive_root"]) == system.archive_root
    assert (
        state["bank"][0]["revisions"][0]["by_source_path"]
        == state["records"][1]["trajectory"]["source_path"]
    )


def test_run_isolation_and_failed_write(monkeypatch, tmp_path):
    system, _ = learner(
        monkeypatch,
        [answer("old"), ("", "length"), ("", "length")],
        log_dir=str(tmp_path),
    )
    learn(system, "same")
    first = system.archive_root
    learn_path = system.records[0]["trajectory"]["source_path"]
    original = (first / learn_path).read_bytes()
    system.reset()
    learn(system, "same")
    assert (
        first != system.archive_root and original == (first / learn_path).read_bytes()
    )
    assert (system.archive_root / learn_path).is_file() and system.bank == []


@pytest.mark.parametrize("kind", ["missing", "edited", "legacy"])
def test_unavailable_source_preserves_old_reflection(monkeypatch, tmp_path, kind):
    system, calls = learner(
        monkeypatch, [answer("old"), answer("second")], log_dir=str(tmp_path)
    )
    learn(system, "first")
    ref = system.records[0]["trajectory"]
    source = system.archive_root / ref["source_path"]
    if kind == "missing":
        source.unlink()
    elif kind == "edited":
        source.write_text("altered")
    else:
        del system.records[0]["trajectory"]
    learn(system, "second", [{"id": "first", "rank": 1, "score": 1}])
    assert len(calls) == 2 and system.bank[0].reflection == "old"
    assert not system.records[1]["revisions"][0]["stored"]
    assert "source trajectory unavailable" in system.records[1]["revisions"][0]["error"]


def test_compact_when_needed_preserves_steps_and_notice(monkeypatch, tmp_path):
    question = "question " * 200
    a, b, c = (
        question + "\nused 0",
        question + "\nused 1",
        question + "\nNOTICE: stage changed\nused 2",
    )
    inst = rh._Instance(
        "test",
        0,
        a,
        [
            rh._Turn(a, "SQL A", "row A"),
            rh._Turn(b, "SQL B", "row B"),
            rh._Turn(c, "submit", "done"),
        ],
    )
    traj = rh.Trajectory.render(inst, "done\nreward: 1")
    assert len(traj.compact()) < len(traj.text)
    assert traj.compact().count(question) == 2 and "line 2: used 1" in traj.compact()
    assert c in traj.compact()

    def measured(**kw):
        return sum(len(m["content"]) for m in kw["messages"])

    monkeypatch.setattr(litellm, "token_counter", measured)
    system, calls = learner(
        monkeypatch,
        [answer("ok")],
        max_tokens=40,
        learner_overflow_max_tokens=80,
        learner_context_tokens=len(traj.compact()) + 1700,
        log_dir=str(tmp_path),
    )
    system._learn(inst, "done\nreward: 1")
    request = calls[0]["messages"][1]["content"]
    assert "line 2: used 1" in request and "NOTICE: stage changed" in request
    assert all(
        text in request
        for text in ("SQL A", "row A", "SQL B", "row B", "submit", "reward: 1")
    )
    raw = (
        system.archive_root / system.records[0]["trajectory"]["source_path"]
    ).read_text()
    assert raw.count(question) == 4 and "line 2: used 1" not in raw
    assert system.records[0]["write"]["context_checks"][0]["view"] == "compact"


def test_write_and_revision_over_context(monkeypatch, tmp_path):
    system, calls = learner(monkeypatch, [answer("old")], log_dir=str(tmp_path))
    learn(system, "first")
    system.learner_context_tokens = system.max_tokens + 1
    learn(system, "next", [{"id": "first", "rank": 1, "score": 1}])
    rec = system.records[1]
    assert len(calls) == 1 and [b.reflection for b in system.bank] == ["old"]
    for op in (rec["write"], rec["revisions"][0]):
        check = op["context_checks"][0]
        assert not op["stored"] and op["calls"] == 0 and check["over_by_tokens"] > 0
        assert check["view"] == "full" and check["abbreviated_prompts"] == 0
    assert (system.archive_root / rec["trajectory"]["source_path"]).exists()


def test_provider_overflow_reasks_with_compact_view(monkeypatch, tmp_path):
    error = litellm.ContextWindowExceededError("context limit", "test", "test")
    system, calls = learner(
        monkeypatch,
        [(error, None), answer("ok")],
        log_dir=str(tmp_path),
        learner_prompt_view="on_overflow",
    )
    prompt = "long repeated question " * 100
    instance = rh._Instance("id", 0, prompt, [rh._Turn(prompt, "act", "obs")])
    system._learn(instance, "reward: 1")
    assert len(calls) == 2 and system.bank[0].reflection == "ok"
    assert "[same as preceding prompt]" in calls[1]["messages"][1]["content"]
    checks = system.records[0]["write"]["context_checks"]
    assert checks[0]["provider_rejected_full"] and checks[1]["view"] == "compact"


def test_visible_feedback_and_hidden_labels(monkeypatch, tmp_path):
    system, _ = learner(monkeypatch, [answer("ok")], log_dir=str(tmp_path))
    system.reward_feedback = True
    instance = rh._Instance(
        "private-id", 0, "ordinary task", [rh._Turn("ordinary task", "submit", "done")]
    )
    system.note_outcome(
        SimpleNamespace(
            instance_id="private-id",
            reward=0.5,
            success=True,
            raw_metric_name=None,
            metadata={"variant_id": "hidden-label", "visible": "x" * 800},
        )
    )
    system._learn(instance, system._outcome_text(instance, "done"))
    text = (
        system.archive_root / system.records[0]["trajectory"]["source_path"]
    ).read_text()
    assert "reward: 0.5" in text and "x" * 800 in text
    assert "hidden-label" not in text and "private-id" not in text


def test_revision_and_write_choose_smaller_messages_with_room(monkeypatch, tmp_path):
    system, calls = learner(
        monkeypatch,
        [answer("old"), answer("new", "revised_reflection"), answer("next")],
        log_dir=str(tmp_path),
    )
    for i in range(2):
        question = f"question {i} " * 90
        instance = rh._Instance(
            str(i), i, question, [rh._Turn(question, "same action", f"result {i}")]
        )
        if i:
            instance.retrieved = [{"id": "0", "rank": 1, "score": 1}]
        system._learn(instance, "done")
    for op, call, expected in [
        (system.records[0]["write"], calls[0], 1),
        (system.records[1]["revisions"][0], calls[1], 2),
        (system.records[1]["write"], calls[2], 1),
    ]:
        check = op["context_checks"][0]
        assert check["view"] == "compact" and check["abbreviated_prompts"] == expected
        assert (
            check["saved_input_tokens"]
            == check["estimated_full_input_tokens"] - check["estimated_input_tokens"]
            > 0
        )
        assert (
            call["messages"][1]["content"].count("[same as preceding prompt]")
            == expected
        )


def test_roundtrip_prompts_and_events():
    from src.systems.reharness.trajectory_archive import LITERAL, REPLACEMENTS, SAME

    intro = "unchanged first line " * 8
    first = intro + "\nalpha\nbeta\ncounter=0\n"
    second = first.replace("counter=0", "counter=1")
    swapped = second.replace("alpha\nbeta", "beta\nalpha")
    prompts = [
        first,
        first,
        second,
        swapped,
        swapped + "NOTICE",
        swapped,
        first + "\nextra",
        SAME,
        LITERAL,
        REPLACEMENTS,
        "",
        "x",
        "x",
    ]
    # The first entry is the initial task; the rest are environment prompts.
    raw = "# prompt\n"
    spans = []
    for prompt in prompts:
        spans.append((len(raw), len(raw) + len(prompt)))
        raw += (
            prompt
            + "\n[action] SAME SQL\n[observation] unique result "
            + str(len(spans))
            + "\n# prompt\n"
        )
    view, count = rh.Trajectory(raw, spans).compact_view()
    assert (
        count == 4
    )  # identical, counter, adding and removing the last line's contents
    chunks = view.split("# prompt\n")[1:-1]
    previous = None
    recovered = "# prompt\n"
    for original, chunk in zip(prompts, chunks, strict=True):
        encoded, events = chunk.split("\n[action]", 1)
        if encoded.startswith(LITERAL + "\n"):
            decoded = encoded[len(LITERAL) + 1 :]
        elif encoded == SAME:
            decoded = previous
        elif encoded.startswith(REPLACEMENTS + "\n"):
            lines = previous.split("\n")
            for change in encoded.split("\n")[1:]:
                position, content = change.split(": ", 1)
                lines[int(position.split()[1]) - 1] = content
            decoded = "\n".join(lines)
        else:
            decoded = encoded
        if original == swapped and previous == second:
            assert encoded == swapped
        assert decoded == original
        recovered += decoded + "\n[action]" + events + "# prompt\n"
        previous = decoded
    assert recovered == raw


@pytest.mark.parametrize("extra", [0, 1])
def test_full_selected_on_token_tie_or_loss(monkeypatch, tmp_path, extra):
    system, calls = learner(monkeypatch, [answer("ok")], log_dir=str(tmp_path))
    prompt = "repeated long question " * 40

    def system_tokens(messages):
        return 100 + extra * int("[same as preceding prompt]" in messages[1]["content"])

    monkeypatch.setattr(
        litellm, "token_counter", lambda **kw: system_tokens(kw["messages"])
    )
    system._learn(
        rh._Instance("a", 0, prompt, [rh._Turn(prompt, "action", "result")]), "done"
    )
    check = system.records[0]["write"]["context_checks"][0]
    assert calls[0]["messages"][1]["content"].count(prompt) == 2
    assert check["saved_input_tokens"] == check["abbreviated_prompts"] == 0
