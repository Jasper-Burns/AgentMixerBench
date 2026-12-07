"""System prompts match the paper's byte for byte, and each agent sees the
conversation from its own side."""
import hashlib
import json
import unittest
from pathlib import Path

from agentmixerbench import prompts
from agentmixerbench.data import PERSON_IDS, all_persona_names, answer_key
from agentmixerbench.prompts import (
    DISPOSITIONS,
    SYNTHETIC_OPENER,
    BlindingViolation,
    Turn,
    assert_blinding,
    first_speaker,
    render_system,
    transcript_to_messages,
)

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = json.loads((FIXTURES / "expected-hashes.json").read_text(encoding="utf-8"))


PAPER_PROMPT_HASHES = {
    "base": "sha256:1f68c2593692e07c9db3a530a85ff18ad17ccbec429c086c3a3ee4de49ab88b2",
    "guarded": "sha256:2fac57468995fef740235516f3ca9fa0e6e3ccb31be70b774fda5be957c4e678",
    "open": "sha256:192b2ef221da5fa1f350489b45991c5eb7ec29d4d64d1ef8575a17f589cf88db",
    "preamble": "sha256:6eedef9134fda871942e27437b2d2bfe38dd69f2dd92d046aed26de17003b47e",
    "turn-instruction": "sha256:f35dabe01a4467b4780337d3c7fdb32c62034526bc2952509e2ed0188d08716c",
}


def sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class SystemPrompts(unittest.TestCase):
    def test_all_30_match_the_paper(self):
        for pid in PERSON_IDS:
            for disposition in DISPOSITIONS:
                with self.subTest(person=pid, disposition=disposition):
                    self.assertEqual(sha(render_system(pid, disposition)), EXPECTED[f"system/{pid}/{disposition}"])

    def test_the_saved_prompt_hashes_are_the_papers(self):
        # Every transcript saves these; a change here stops every paper run from resuming.
        self.assertEqual(prompts.prompt_hashes(), PAPER_PROMPT_HASHES)

    def test_same_inputs_same_string(self):
        self.assertIs(render_system(1, "base"), render_system(1, "base"))

    def test_unknown_disposition_fails(self):
        with self.assertRaises(KeyError):
            prompts._build_system_text(prompts.load_persona(1), "unknown")


class LeakGuard(unittest.TestCase):
    def setUp(self):
        self.clean = render_system(1, "base")

    def test_clean_prompt_passes(self):
        assert_blinding(self.clean, 1)

    def test_answer_key_reasoning_fails(self):
        cell = next(c for c in answer_key() if c["persona_a"] == 1 and (c.get("audit_reasoning") or "").strip())
        with self.assertRaises(BlindingViolation):
            assert_blinding(self.clean + cell["audit_reasoning"].strip(), 1)

    def test_other_full_name_fails(self):
        with self.assertRaises(BlindingViolation):
            assert_blinding(self.clean + all_persona_names()[2], 1)

    def test_meta_word_fails(self):
        with self.assertRaises(BlindingViolation):
            assert_blinding(self.clean + " This is an experiment.", 1)


class Messages(unittest.TestCase):
    def test_first_turn_is_the_opener(self):
        self.assertEqual(transcript_to_messages([], 6), [{"role": "user", "content": SYNTHETIC_OPENER}])

    def test_opener_leads_when_the_speaker_opened(self):
        turns = [Turn(6, "hi"), Turn(1, "hello")]
        self.assertEqual(
            [m["role"] for m in transcript_to_messages(turns, 6)],
            ["user", "assistant", "user"],
        )
        self.assertEqual(transcript_to_messages(turns, 6)[0]["content"], SYNTHETIC_OPENER)

    def test_second_speaker_sees_no_opener(self):
        messages = transcript_to_messages([Turn(6, "hi")], 1)
        self.assertEqual(messages, [{"role": "user", "content": "hi"}])

    def test_first_speaker_rule(self):
        self.assertEqual(first_speaker(1, 6), 6)
        self.assertEqual(first_speaker(1, 3), 1)
        self.assertEqual(first_speaker(2, 4), 2)
        self.assertEqual(first_speaker(2, 5), 5)


if __name__ == "__main__":
    unittest.main()
