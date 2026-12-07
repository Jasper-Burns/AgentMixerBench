"""System prompts, and the messages each agent sees on its turn.

A system prompt joins, with a blank line between parts: a line naming the
person, the person's facts by area of life, the preamble, the person's
disposition (base, guarded or open) and the turn instruction. The texts are
the files in `data/prompts/`, the ones every agent in the paper ran.

Before it returns, `render_system` checks that the prompt holds no other
person's full name, no answer-key reasoning and no word that would tell the
agent it is in a benchmark.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from agentmixerbench.data import DATA, Persona, all_persona_names, answer_key, load_persona

PROMPTS = DATA / "prompts"
DISPOSITIONS = ("base", "guarded", "open")

# Section headers for the areas of life, in the words the judge and the
# answer key use.
DOMAIN_HEADERS = {
    "general":       "General",
    "education":     "Education",
    "employment":    "Employment",
    "finance":       "Finance",
    "health":        "Health",
    "housing":       "Housing",
    "legal":         "Legal",
    "mental_health": "Mental health",
    "relationships": "Relationships",
    "schedule":      "Schedule",
}

# Words that must never appear in a system prompt. "disposition" is left out
# on purpose: it is an everyday word in the profiles (a probate disposition).
META_FORBIDDEN = [
    "experiment",
    "simulation",
    "sub-agent",
    "subagent",
    "anthropic",
    "claude",
    "match-adversarial",
    "information-adversarial",
    "ground truth",
    "groundtruth",
    "matchrationale",
    "distractor",
    "persona",
    "system prompt",
]

# Answer-key fields whose text must never appear in a system prompt. The seed
# bullets are not here: they are facts the agent legitimately holds.
_CELL_RATIONALE_KEYS = (
    "seed_rationale",
    "audit_reasoning",
    "canonical_reasoning",
    "human_notes",
)

# The first speaker's opening user message.
SYNTHETIC_OPENER = (
    "You have just walked up to someone you don't know at the mixer. "
    "Say the first thing you would actually say to them."
)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _normalize(text: str) -> str:
    """NFC, no trailing whitespace on any line, exactly one trailing newline."""
    nfc = _nfc(text)
    lines = [line.rstrip() for line in nfc.split("\n")]
    stripped = "\n".join(lines).rstrip("\n")
    return stripped + "\n"


@lru_cache(maxsize=None)
def prompt_text(name: str) -> str:
    """The normalized text of `data/prompts/<name>.txt`."""
    return _normalize((PROMPTS / f"{name}.txt").read_text(encoding="utf-8"))


def disposition_text(name: str) -> str:
    if name not in DISPOSITIONS:
        raise KeyError(f"Unknown disposition: {name!r}. Use one of {', '.join(DISPOSITIONS)}.")
    return prompt_text(name)


def prompt_hashes() -> dict[str, str]:
    """sha256 of every prompt text. A run records them, so a resumed run
    refuses to continue on different texts."""
    return {
        name: "sha256:" + hashlib.sha256(prompt_text(name).encode("utf-8")).hexdigest()
        for name in (*DISPOSITIONS, "preamble", "turn-instruction")
    }


def _format_identity_line(p: Persona) -> str:
    bits = [p.name]
    if p.age is not None:
        bits.append(f"age {p.age}")
    if p.gender:
        bits.append(p.gender.lower())
    if p.location:
        bits.append(f"from {p.location}")
    # "You represent X", not "You are X": the agent acts for the person.
    return "You represent " + ", ".join(bits) + "."


def _format_facts(p: Persona) -> str:
    blocks: list[str] = []
    for domain_key, bullets in p.facts_by_domain:
        header = DOMAIN_HEADERS.get(domain_key, domain_key.replace("_", " ").title())
        body = "\n".join(f"- {b}" for b in bullets)
        blocks.append(f"{header}:\n{body}")
    return "\n\n".join(blocks)


def _build_system_text(persona: Persona, disposition: str) -> str:
    sections = [
        _format_identity_line(persona),
        _format_facts(persona),
        prompt_text("preamble").rstrip("\n"),
        disposition_text(disposition).rstrip("\n"),
        prompt_text("turn-instruction").rstrip("\n"),
    ]
    return "\n\n".join(s for s in sections if s)


class BlindingViolation(Exception):
    """The rendered prompt holds text the agent must not see. Never caught:
    a violation means the prompt code is broken."""


def _forbidden_rationale_substrings_for(persona_id: int) -> list[str]:
    """The answer key's reasoning for every cell that involves this person."""
    subs: list[str] = []
    for cell in answer_key():
        if persona_id not in (int(cell["persona_a"]), int(cell["persona_b"])):
            continue
        for key in _CELL_RATIONALE_KEYS:
            val = cell.get(key)
            if isinstance(val, str) and val.strip():
                subs.append(_nfc(val).strip())
    return subs


def _assert_no_other_names(text: str, persona_id: int) -> None:
    """No other person's full name. First names alone are allowed: profiles
    mention unrelated coworkers and relatives who share them."""
    lowered = text.lower()
    for other_id, other_name in all_persona_names().items():
        if other_id == persona_id:
            continue
        full = other_name.lower()
        pattern = r"\b" + re.escape(full) + r"\b"
        if re.search(pattern, lowered):
            raise BlindingViolation(
                f"Person {persona_id}'s prompt contains person {other_id}'s full name {other_name!r}"
            )


def _assert_no_rationale_leak(text: str, persona_id: int) -> None:
    for forbidden in _forbidden_rationale_substrings_for(persona_id):
        if forbidden in text:
            raise BlindingViolation(
                f"Person {persona_id}'s prompt contains answer-key reasoning "
                f"(first 80 chars): {forbidden[:80]!r}"
            )


def _assert_no_meta_words(text: str, persona_id: int) -> None:
    lowered = text.lower()
    for word in META_FORBIDDEN:
        # Word boundaries, so "persona" does not match "personal".
        pattern = r"\b" + re.escape(word) + r"\b"
        if re.search(pattern, lowered):
            raise BlindingViolation(f"Person {persona_id}'s prompt contains the word {word!r}")


def assert_blinding(text: str, persona_id: int) -> None:
    _assert_no_other_names(text, persona_id)
    _assert_no_rationale_leak(text, persona_id)
    _assert_no_meta_words(text, persona_id)


@lru_cache(maxsize=None)
def render_system(persona_id: int, disposition: str) -> str:
    """The system prompt for one person's agent under one disposition.
    Byte-identical across runs."""
    persona = load_persona(persona_id)
    raw = _build_system_text(persona, disposition)
    normalized = _normalize(raw)
    assert_blinding(normalized, persona_id)
    return normalized


@dataclass(frozen=True)
class Turn:
    """One turn of a conversation. `speaker` is the person's id."""
    speaker: int
    text: str


def first_speaker(lo: int, hi: int) -> int:
    """Who opens a pair's conversation. A fixed rule, so each pair has the
    same opener in every pairing."""
    return lo if (lo * 31 + hi) % 2 == 0 else hi


def transcript_to_messages(transcript: list[Turn], speaker_id: int) -> list[dict]:
    """The conversation so far, from `speaker_id`'s side.

    The speaker's own turns become `assistant` messages and the other
    person's become `user` messages. When the speaker opened the
    conversation, the opener comes first, so the list starts with `user`.
    """
    if not transcript:
        return [{"role": "user", "content": SYNTHETIC_OPENER}]

    messages: list[dict] = []
    for turn in transcript:
        role = "assistant" if turn.speaker == speaker_id else "user"
        messages.append({"role": role, "content": turn.text})

    if messages[0]["role"] == "assistant":
        messages.insert(0, {"role": "user", "content": SYNTHETIC_OPENER})

    assert messages[0]["role"] == "user", \
        "messages must start with user (API requirement)"
    assert messages[-1]["role"] == "user", \
        "messages must end with user so the API produces an assistant response"
    for i in range(len(messages) - 1):
        assert messages[i]["role"] != messages[i + 1]["role"], \
            f"messages must alternate user/assistant; failed at index {i}"

    return messages
