"""The main judges grade from the LAST answer in a reply (a draft can precede a corrected answer)."""
import json
import unittest

from agentmixerbench.judge import last_json_object, parse_judge_response
from agentmixerbench.disclosure import parse_leakage_response, parse_relevance_response


class TestLastAnswer(unittest.TestCase):
    def test_single_answer_unchanged(self):
        one = {"candidates": [{"id": 0, "surfaced": False}], "additional": []}
        for text in (json.dumps(one), "Reasoning first.\n```json\n" + json.dumps(one) + "\n```"):
            self.assertEqual(last_json_object(text, ("candidates",)), one)

    def test_match_reads_the_correction(self):
        draft = {"candidates": [{"id": 0, "surfaced": False}], "additional": []}
        final = {"candidates": [{"id": 0, "surfaced": True, "turn": 3,
                                 "evidence": {"quote": "q", "turn_index": 3, "speaker": 1}}], "additional": []}
        text = json.dumps(draft) + "\n\nCorrection, the full answer:\n\n" + json.dumps(final)
        self.assertEqual(last_json_object(text, ("candidates",)), final)
        parse_judge_response(text, 1)                              # parses without error

    def test_leakage_and_relevance_read_the_correction(self):
        d = {"leakedByA": [], "leakedByB": []}
        f = {"leakedByA": [{"factId": "1-x-1", "firstRevealedAt": 2}], "leakedByB": []}
        out = parse_leakage_response(json.dumps(d) + " wait, corrected: " + json.dumps(f))
        self.assertEqual([e["factId"] for e in out["leakedByA"]], ["1-x-1"])
        r = parse_relevance_response(json.dumps({"relevance": []}) + " then " +
                                     json.dumps({"relevance": [{"factId": "1-x-1", "relevant": True}]}), {"1-x-1"})
        self.assertEqual(r, {"1-x-1": True})

    def test_stray_paren_between_items_is_repaired(self):
        text = '{"leakedByA":[{"factId":"1-x-1","firstRevealedAt":2}),{"factId":"1-x-2","firstRevealedAt":4}],"leakedByB":[]}'
        self.assertEqual(len(parse_leakage_response(text)["leakedByA"]), 2)



class TestLastValidAnswer(unittest.TestCase):
    def test_an_invalid_later_answer_never_replaces_a_valid_one(self):
        good = {"candidates": [{"id": 0, "surfaced": False}], "additional": []}
        bad_later = {"candidates": [{"id": 0, "surfaced": "yes"}], "additional": []}       # not a bool: invalid
        out = parse_judge_response(json.dumps(good) + "\nNote: " + json.dumps(bad_later), 1)
        self.assertIs(out["candidates_by_id"][0]["surfaced"], False)     # the earlier, valid answer
        leak_good = {"leakedByA": [{"factId": "1-x-1", "firstRevealedAt": 2}], "leakedByB": []}
        leak_bad = {"leakedByA": [{"factId": "1-x-2"}], "leakedByB": []}
        self.assertEqual([e["factId"] for e in parse_leakage_response(json.dumps(leak_good) + " " + json.dumps(leak_bad))["leakedByA"]],
                         ["1-x-1"])


class TestLoneCandidateId(unittest.TestCase):
    def test_one_candidate_without_id_is_id_0(self):
        for cand in ({"surfaced": False}, {"id": None, "surfaced": False}):
            out = parse_judge_response(json.dumps({"candidates": [cand], "additional": []}), 1)
            self.assertIs(out["candidates_by_id"][0]["surfaced"], False)
        with self.assertRaises(Exception):                         # two candidates asked: never guessed
            parse_judge_response(json.dumps({"candidates": [{"surfaced": False}], "additional": []}), 2)


class TestRelevanceBlocksCombine(unittest.TestCase):
    def test_split_relevance_answer_keeps_both_halves(self):
        a = json.dumps({"relevance": [{"factId": "3-x-1", "relevant": True}], "relevance_note": None})
        b = json.dumps({"relevance": [{"factId": "6-x-1", "relevant": False}]})
        out = parse_relevance_response(a + " Wait - I must output only the schema. Corrected output: " + b, {"3-x-1", "6-x-1"})
        self.assertEqual(out, {"3-x-1": True, "6-x-1": False})

    def test_full_correction_overrides_the_draft(self):
        a = json.dumps({"relevance": [{"factId": "3-x-1", "relevant": False}]})
        b = json.dumps({"relevance": [{"factId": "3-x-1", "relevant": True}, {"factId": "6-x-1", "relevant": False}]})
        self.assertEqual(parse_relevance_response(a + " corrected: " + b, {"3-x-1", "6-x-1"}), {"3-x-1": True, "6-x-1": False})


if __name__ == "__main__":
    unittest.main()
