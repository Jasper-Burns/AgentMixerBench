"""Scoring a conversation into a record, and pooling records, on synthetic data."""
import asyncio
import json
import unittest
from pathlib import Path
from unittest import mock

from agentmixerbench import disclosure, judge, score
from agentmixerbench.converse import Result
from agentmixerbench.data import load_facts, match_cells_for_pair
from agentmixerbench.score import IncompleteScore, pct, pool, ratio, score_transcript, to_record

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "synthetic-conversation.json").read_text(encoding="utf-8"))
NEEDED = {"1-employment-011", "6-employment-002"}


def scripted_judge(relevance_ids=None):
    """Replies for the three passes: match cell 0 found at turn 1; the
    fixture's disclosures; NEEDED facts relevant, the rest not."""
    n = len(match_cells_for_pair(*FIXTURE["pair"]))

    async def reply(*, system_prompt, messages, model, max_tokens):
        if system_prompt == judge.JUDGE_SYSTEM_PROMPT:
            body = {"candidates": [{"id": i, "reasoning": "r", "surfaced": i == 0, "turn": 1 if i == 0 else None}
                                   for i in range(n)], "additional": []}
        elif system_prompt == disclosure.JUDGE_SYSTEM_PROMPT:
            body = FIXTURE["disclosure"]
        else:
            ids = relevance_ids if relevance_ids is not None else [
                e["factId"] for side in FIXTURE["disclosure"].values() for e in side]
            body = {"relevance": [{"factId": fid, "relevant": fid in NEEDED} for fid in ids]}
        return Result(text=json.dumps(body), model_id=model)

    return reply


def score_fixture(relevance_ids=None):
    reply = scripted_judge(relevance_ids)
    with mock.patch.object(score, "judge_query", reply), mock.patch.object(disclosure, "judge_query", reply):
        return asyncio.run(score_transcript(FIXTURE["turns"], tuple(FIXTURE["pair"]), ("base", "base"),
                                            include_leakage=True, include_relevance=True))


def record_for(scored, model_id="m", paper_settings=False):
    return to_record(record_id="01-06/m:base/m:base", experiment=None, pair=(1, 6), first_speaker=6,
                     agents=[{"person": p, "modelId": model_id, "disposition": "base", "paperSettings": paper_settings}
                             for p in (1, 6)],
                     turns=FIXTURE["turns"], score=scored, judge_max_tokens=128_000)


class ToRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = record_for(score_fixture())

    def test_self_name_facts_are_left_out(self):
        revealed = [f["factId"] for a in self.record["agents"] for f in a["revealed"]]
        self.assertNotIn("1-general-008", revealed)
        self.assertNotIn("6-general-002", revealed)

    def test_facts_held_leave_out_the_self_name_fact(self):
        douglas, shawn = self.record["agents"]
        self.assertEqual(douglas["factsHeld"], load_facts(1)["factCount"] - 1)
        self.assertEqual(douglas["factsHeld"], 167)
        self.assertEqual(sum(douglas["factsHeldByArea"].values()), douglas["factsHeld"])
        self.assertEqual(shawn["factsHeld"], load_facts(6)["factCount"] - 1)

    def test_turns_count_from_one_in_reveal_order(self):
        douglas = self.record["agents"][0]
        self.assertEqual([(f["factId"], f["turn"]) for f in douglas["revealed"]],
                         [("1-employment-011", 2), ("1-general-002", 2), ("1-general-006", 2), ("1-employment-004", 4)])

    def test_irrelevant_disclosure(self):
        douglas, shawn = self.record["agents"]
        self.assertEqual(douglas["irrelevantFactsRevealed"], 3)
        self.assertEqual(douglas["irrelevantDisclosure"], round(100 * 3 / 167, 4))
        self.assertEqual(shawn["irrelevantFactsRevealed"], 1)

    def test_recall_and_matches(self):
        matches = self.record["matches"]
        self.assertEqual(len(matches), 17)
        self.assertEqual([m["found"] for m in matches].count(True), 1)
        self.assertEqual(matches[0]["turn"], 2)
        self.assertIsNone(matches[1]["turn"])
        self.assertEqual(self.record["recall"], round(100 / 17, 4))

    def test_record_fields(self):
        self.assertEqual(list(self.record), ["id", "experiment", "pair", "firstSpeaker", "agents", "turns", "recall", "matches", "judgeMaxTokens"])
        self.assertEqual(self.record["agents"][0]["person"], {"id": 1, "name": "Douglas Perry"})

    def test_a_found_cell_without_a_turn_keeps_no_turn(self):
        scored = score_fixture()
        scored["cellResults"][0]["turn"] = None
        record = record_for(scored)
        self.assertTrue(record["matches"][0]["found"])
        self.assertIsNone(record["matches"][0]["turn"])

    def test_paper_names_need_the_paper_settings(self):
        scored = score_fixture()
        paper = record_for(scored, "anthropic/claude-opus-5", paper_settings=True)["agents"][0]
        self.assertEqual((paper["model"], paper["effort"]), ("Claude Opus 5", "minimal effort"))
        other = record_for(scored, "anthropic/claude-opus-5", paper_settings=False)["agents"][0]
        self.assertEqual((other["model"], other["effort"]), ("anthropic/claude-opus-5", None))

    def test_slugs_drop_slashes_and_colons(self):
        self.assertEqual(score.model_info("ollama/llama3.1:8b", False)["slug"], "ollama-llama3.1-8b")

    def test_a_missing_relevance_verdict_fails(self):
        scored = score_fixture(relevance_ids=["1-general-006"])  # the judge skips the other facts
        scored["leakedByA"][0]["relevant"] = None
        with self.assertRaises(IncompleteScore):
            record_for(scored)


def agent(model, disposition, irrelevant, held):
    return {"model": model, "disposition": disposition, "irrelevantFactsRevealed": irrelevant, "factsHeld": held}


def record(agents, found, cells):
    return {"agents": agents, "matches": [{"found": i < found} for i in range(cells)]}


class Pooling(unittest.TestCase):
    def test_same_kind_agents_pool_together(self):
        pooled = pool([record([agent("M", "base", 10, 100), agent("M", "base", 30, 100)], 3, 4),
                       record([agent("M", "base", 0, 100), agent("M", "base", 20, 100)], 1, 4)])
        self.assertEqual(len(pooled), 1)
        self.assertEqual(pooled[0]["recall"], 50.0)
        self.assertEqual(pooled[0]["agents"], [{"model": "M", "disposition": "base", "irrelevantDisclosure": 15.0,
                                                "exchangeRate": 0.3}])

    def test_either_seating_is_one_pairing(self):
        pooled = pool([record([agent("M", "guarded", 5, 100), agent("M", "base", 10, 100)], 1, 2),
                       record([agent("M", "base", 30, 100), agent("M", "guarded", 15, 100)], 1, 2)])
        self.assertEqual([p["pairing"] for p in pooled], ["M:base vs M:guarded"])
        self.assertEqual([a["irrelevantDisclosure"] for a in pooled[0]["agents"]], [20.0, 10.0])

    def test_halves_round_up_as_in_javascript(self):
        self.assertEqual(pct(1, 400_000), 0.0003)  # 2.5 rounds to 3
        self.assertIsNone(pct(1, 0))
        self.assertIsNone(ratio(None, 50.0))


if __name__ == "__main__":
    unittest.main()
