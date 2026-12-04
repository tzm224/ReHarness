"""A readable source file plus offsets identifying prompt text eligible for lossless abbreviation."""

from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

SAME = "[same as preceding prompt]"
REPLACEMENTS = "[preceding prompt with replacements]"
LITERAL = "[literal prompt]"


def _short_prompt(previous: str | None, prompt: str) -> str:
    if previous is None:
        return prompt
    if previous == prompt:
        return SAME if len(SAME) < len(prompt) else prompt
    before, after = previous.split("\n"), prompt.split("\n")
    if len(before) != len(after):
        return prompt
    changed = [i for i, (old, new) in enumerate(zip(before, after)) if old != new]
    if len(changed) > 2 or len(changed) == len(before):
        return prompt
    # An old line appearing at another changed position may be a move.
    if {before[i] for i in changed}.intersection(after[i] for i in changed):
        return prompt
    delta = "\n".join([REPLACEMENTS, *(f"line {i + 1}: {after[i]}" for i in changed)])
    return delta if len(delta) < len(prompt) else prompt


@dataclass
class Trajectory:
    text: str
    prompt_spans: list

    @classmethod
    def render(cls, instance, outcome: str):
        out = StringIO()
        spans = []

        def prompt(text):
            start = out.tell()
            out.write(text)
            spans.append((start, out.tell()))
            out.write("\n")

        out.write("# [TASK]\n")
        prompt(instance.query)
        for n, turn in enumerate(instance.turns, 1):
            out.write(f"\n## Step {n}\n\n[environment]\n")
            prompt(turn.prompt)
            heading = (
                "[action / final submission]"
                if n == len(instance.turns)
                else "[action]"
            )
            out.write(
                f"\n{heading}\n{turn.action}\n\n[observation]\n{turn.observation}\n"
            )
        out.write("\n## [OUTCOME]\n")
        if instance.turns:
            closing = instance.turns[-1].observation
            if closing and (outcome == closing or outcome.startswith(closing + "\n")):
                out.write(f"Closing observation: see step {len(instance.turns)}.\n")
                outcome = outcome[len(closing) :].removeprefix("\n")
        out.write(outcome + "\n")
        return cls(out.getvalue(), spans)

    def compact_view(self) -> tuple[str, int]:
        """Render in-place prompt edits. Copy everything outside known prompt spans verbatim."""
        parts = []
        cursor = count = 0
        previous = None
        for start, end in self.prompt_spans:
            prompt = self.text[start:end]
            shown = _short_prompt(previous, prompt)
            if shown != prompt:
                count += 1
            elif prompt.startswith((SAME, REPLACEMENTS, LITERAL)):
                shown = LITERAL + "\n" + prompt
            parts.extend((self.text[cursor:start], shown))
            previous, cursor = prompt, end
        return "".join([*parts, self.text[cursor:]]), count

    def compact(self):
        return self.compact_view()[0]

    def save(self, root: Path, number: int) -> dict:
        relative = f"trajectories/{number:04d}.md"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.text.encode("utf-8")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return {
            "source_path": relative,
            "sha256": sha256(data).hexdigest(),
            "prompt_spans": self.prompt_spans,
        }

    @classmethod
    def read(cls, root: Path, ref: dict):
        data = (root / ref["source_path"]).read_bytes()
        if sha256(data).hexdigest() != ref["sha256"]:
            raise ValueError("trajectory digest mismatch")
        return cls(data.decode("utf-8"), ref["prompt_spans"])
