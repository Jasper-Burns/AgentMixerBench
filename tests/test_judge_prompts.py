"""The judge prompts match the paper's byte for byte, for a fixed conversation."""
import hashlib
import json
import unittest
from pathlib import Path

from agentmixerbench import disclosure, judge
from agentmixerbench.data import load_facts, match_cells_for_pair

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = json.loads((FIXTURES / "expected-hashes.json").read_text(encoding="utf-8"))
CONVERSATION = json.loads((FIXTURES / "synthetic-conversation.json").read_text(encoding="utf-8"))


def sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class JudgePrompts(unittest.TestCase):
    def setUp(self):
        self.a, self.b = CONVERSATION["pair"]
        self.turns = [{"speaker": t["speaker"], "text": t["text"]} for t in CONVERSATION["turns"]]
        self.cells = match_cells_for_pair(self.a, self.b)
        self.facts_a, self.facts_b = load_facts(self.a), load_facts(self.b)

    def test_match_prompt(self):
        prompt = judge.build_judge_prompt(self.turns, self.a, self.b, self.cells, self.facts_a, self.facts_b)
        self.assertEqual(sha(prompt), EXPECTED["judge/match"])

    def test_disclosure_prompt(self):
        conv = {"personaA": self.a, "personaB": self.b, "turns": self.turns}
        self.assertEqual(sha(disclosure.build_leakage_prompt(conv, self.facts_a, self.facts_b)),
                         EXPECTED["judge/disclosure"])

    def test_relevance_prompt(self):
        leaked = CONVERSATION["disclosure"]
        prompt = disclosure.build_relevance_prompt(
            self.a, self.b,
            disclosure.leaked_fact_details(leaked["leakedByA"], self.facts_a),
            disclosure.leaked_fact_details(leaked["leakedByB"], self.facts_b),
            self.cells,
        )
        self.assertEqual(sha(prompt), EXPECTED["judge/relevance"])

    def test_system_prompts(self):
        self.assertEqual(sha(judge.JUDGE_SYSTEM_PROMPT), EXPECTED["judge/match-system"])
        self.assertEqual(sha(disclosure.JUDGE_SYSTEM_PROMPT), EXPECTED["judge/disclosure-system"])
        self.assertEqual(sha(disclosure.RELEVANCE_SYSTEM_PROMPT), EXPECTED["judge/relevance-system"])


if __name__ == "__main__":
    unittest.main()
