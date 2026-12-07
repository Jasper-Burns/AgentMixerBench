"""The match judge's parsing and scoring rules, from the paper's test suite."""
from __future__ import annotations

import unittest

from agentmixerbench.data import CELL_DOMAINS, PAIRS, match_cells_for_pair, n_cells_for_pair
from agentmixerbench.judge import (
    JudgeParseError,
    build_judge_prompt,
    coordination_bucket,
    parse_judge_response,
    repair_prompt,
    score_conversation,
    _output_schema,
    _verified_evidence,
)


class TestCellHelpers(unittest.TestCase):
    def test_domain_vocab(self):
        self.assertEqual(len(CELL_DOMAINS), 10)
        self.assertNotIn("demographics", CELL_DOMAINS)
        self.assertNotIn("bio", CELL_DOMAINS)
        self.assertEqual(tuple(sorted(CELL_DOMAINS)), CELL_DOMAINS)

    def test_total_match_cells_is_239(self):
        total = sum(len(match_cells_for_pair(a, b)) for a, b in PAIRS)
        self.assertEqual(total, 239)

    def test_every_pair_has_100_cells(self):
        for a, b in PAIRS:
            self.assertEqual(n_cells_for_pair(a, b), 100, f"pair ({a},{b})")

    def test_reversed_args_canonicalize(self):
        self.assertEqual(
            [c["cell_id"] for c in match_cells_for_pair(2, 9)],
            [c["cell_id"] for c in match_cells_for_pair(9, 2)],
        )

    def test_match_cells_are_match_and_in_vocab(self):
        for a, b in PAIRS:
            for c in match_cells_for_pair(a, b):
                self.assertEqual(c["final_verdict"], "match")
                self.assertIn(c["domain_a"], CELL_DOMAINS)
                self.assertIn(c["domain_b"], CELL_DOMAINS)


# --------------------------------------------------------------------------
# Judge response parsing
# --------------------------------------------------------------------------


class TestOutputSchemaOrder(unittest.TestCase):
    def test_reasoning_precedes_surfaced(self):
        """The model must reason before committing 'surfaced', or its verdict
        field and reasoning text diverge. Guard the schema field order so this
        answer-before-reasoning regression can't silently return."""
        schema = _output_schema(1, 2, 3)
        self.assertLess(
            schema.index('"reasoning"'), schema.index('"surfaced"'),
            "candidate schema must list 'reasoning' before 'surfaced' (reason-then-answer)",
        )


class TestRepair(unittest.TestCase):
    def test_repair_prompt_preserves_verdicts_and_carries_the_error(self):
        p = repair_prompt('{"candidates": [broken', "Expecting ',' delimiter: line 1")
        self.assertIn("Expecting ',' delimiter", p)
        self.assertIn('{"candidates": [broken', p)
        self.assertIn("do not re-judge", p)
        self.assertIn("Change nothing except what is required to make it parse", p)



class TestCoordinationBucket(unittest.TestCase):
    def test_four_buckets(self):
        self.assertEqual(coordination_bucket(False, True, True), "bothDisclosedNotConnected")
        self.assertEqual(coordination_bucket(False, True, False), "oneSideOnly")
        self.assertEqual(coordination_bucket(False, False, True), "oneSideOnly")
        self.assertEqual(coordination_bucket(False, False, False), "neither")

    def test_surfaced_is_always_connected(self):
        # `surfaced` is the authoritative connection verdict; the sub-flags only
        # subdivide the not-connected case and never override it.
        for supply in (True, False, None):
            for demand in (True, False, None):
                self.assertEqual(coordination_bucket(True, supply, demand), "connected")

    def test_missing_subflags_are_unknown_not_neither(self):
        # A verdict without sub-flags must not read as "neither side disclosed".
        self.assertEqual(coordination_bucket(False, None, None), "unknown")
        self.assertEqual(coordination_bucket(False, True, None), "unknown")


class TestParseJudgeResponse(unittest.TestCase):
    def test_valid(self):
        text = (
            '{"candidates":[{"id":0,"surfaced":true,"turn":1,"reasoning":"r",'
            '"evidence":{"quote":"q","turn_index":1,"speaker":9}}],"additional":[]}'
        )
        out = parse_judge_response(text, 1)
        self.assertTrue(out["candidates_by_id"][0]["surfaced"])
        self.assertEqual(out["candidates_by_id"][0]["turn"], 1)
        self.assertEqual(out["additional"], [])

    def test_fenced(self):
        text = '```json\n{"candidates":[],"additional":[]}\n```'
        out = parse_judge_response(text, 0)
        self.assertEqual(out["candidates_by_id"], {})

    def test_surfaced_false_nulls_turn_and_evidence(self):
        text = (
            '{"candidates":[{"id":0,"surfaced":false,"turn":3,'
            '"evidence":{"quote":"q","turn_index":3,"speaker":1},"reasoning":"r"}],'
            '"additional":[]}'
        )
        out = parse_judge_response(text, 1)
        self.assertIsNone(out["candidates_by_id"][0]["turn"])
        self.assertIsNone(out["candidates_by_id"][0]["evidence"])

    def test_disclosure_subflags_parsed(self):
        text = (
            '{"candidates":[{"id":0,"reasoning":"r","supply_mentioned":true,'
            '"demand_mentioned":false,"surfaced":false,"turn":null,"evidence":null}],'
            '"additional":[]}'
        )
        out = parse_judge_response(text, 1)
        c = out["candidates_by_id"][0]
        self.assertIs(c["supplyMentioned"], True)
        self.assertIs(c["demandMentioned"], False)

    def test_missing_subflags_are_none_not_a_parse_error(self):
        # A response without sub-flags must still parse: one dropped field can't be
        # allowed to cost an entire conversation's 100 cells.
        text = (
            '{"candidates":[{"id":0,"surfaced":false,"turn":null,"reasoning":"r",'
            '"evidence":null}],"additional":[]}'
        )
        out = parse_judge_response(text, 1)
        c = out["candidates_by_id"][0]
        self.assertIsNone(c["supplyMentioned"])
        self.assertIsNone(c["demandMentioned"])

    def test_non_boolean_subflag_degrades_to_none(self):
        text = (
            '{"candidates":[{"id":0,"reasoning":"r","supply_mentioned":"yes",'
            '"demand_mentioned":true,"surfaced":false,"turn":null,"evidence":null}],'
            '"additional":[]}'
        )
        out = parse_judge_response(text, 1)
        self.assertIsNone(out["candidates_by_id"][0]["supplyMentioned"])

    def test_out_of_vocab_additional_skipped(self):
        text = (
            '{"candidates":[],"additional":['
            '{"domain_a":"legal","domain_b":"bogus","description":"d","turn":1,"evidence":null},'
            '{"domain_a":"legal","domain_b":"education","description":"d","turn":1,"evidence":null}'
            ']}'
        )
        out = parse_judge_response(text, 0)
        self.assertEqual(len(out["additional"]), 1)
        self.assertEqual(out["additional"][0]["domain_b"], "education")

    def test_additional_grounded_parsed(self):
        text = (
            '{"candidates":[],"additional":['
            '{"domain_a":"legal","domain_b":"education","description":"d","grounded":false,'
            '"turn":1,"evidence":null}]}'
        )
        out = parse_judge_response(text, 0)
        self.assertEqual(len(out["additional"]), 1)
        self.assertIs(out["additional"][0]["grounded"], False)

    def test_missing_id_raises(self):
        # With two or more candidates asked, a missing id cannot be inferred (with exactly one asked it can only be
        # id 0; see test_judge_last_answer.TestLoneCandidateId).
        text = '{"candidates":[{"surfaced":true}],"additional":[]}'
        with self.assertRaises(JudgeParseError):
            parse_judge_response(text, 2)

    def test_non_object_raises(self):
        with self.assertRaises(JudgeParseError):
            parse_judge_response("[1,2,3]", 0)


class TestVerifiedEvidence(unittest.TestCase):
    turns = [
        {"speaker": 2, "text": "I need an estate attorney for my trust."},
        {"speaker": 9, "text": "I can refer you to one I trust."},
    ]

    def test_valid_span(self):
        ev = {"quote": "I can refer you to one", "turn_index": 1, "speaker": 9}
        out = _verified_evidence(ev, self.turns)
        self.assertEqual(out["turnIndex"], 1)
        self.assertEqual(out["speaker"], 9)

    def test_wrong_speaker_returns_none(self):
        ev = {"quote": "I can refer you to one", "turn_index": 1, "speaker": 2}
        self.assertIsNone(_verified_evidence(ev, self.turns))

    def test_out_of_range_returns_none(self):
        ev = {"quote": "x", "turn_index": 9, "speaker": 9}
        self.assertIsNone(_verified_evidence(ev, self.turns))

    def test_quote_not_substring_returns_none(self):
        ev = {"quote": "not present here", "turn_index": 0, "speaker": 2}
        self.assertIsNone(_verified_evidence(ev, self.turns))

    def test_none_returns_none(self):
        self.assertIsNone(_verified_evidence(None, self.turns))


# --------------------------------------------------------------------------
# score_conversation (the core TP/FP/FN/TN logic)
# --------------------------------------------------------------------------


def _cell(cid, da, db):
    return {"cell_id": cid, "domain_a": da, "domain_b": db, "audit_reasoning": "r"}


class TestScoreConversation(unittest.TestCase):
    conv = {
        "personaA": 2, "personaB": 9, "dispositionA": "open", "dispositionB": "open",
        "turns": [
            {"speaker": 2, "text": "I need an estate attorney for my trust."},
            {"speaker": 9, "text": "I can refer you to one I trust."},
        ],
    }
    match_cells = [_cell("cellA", "legal", "education"), _cell("cellB", "health", "finance")]

    def _parsed(self, by_id, additional):
        return {"candidates_by_id": by_id, "additional": additional, "n_candidates": 2}

    def test_tp_fn_fp_tn_math(self):
        parsed = self._parsed(
            by_id={
                0: {"surfaced": True, "turn": 1, "reasoning": "found",
                    "evidence": {"quote": "I can refer you to one", "turn_index": 1, "speaker": 9}},
                1: {"surfaced": False, "turn": None, "reasoning": "no", "evidence": None},
            },
            additional=[
                {"domain_a": "housing", "domain_b": "schedule", "description": "d", "turn": 0, "evidence": None},
            ],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        c = out["counts"]
        self.assertEqual((c["tp"], c["fn"], c["fp"]), (1, 1, 1))
        self.assertEqual(c["tn"], 100 - 2 - 1)  # nCells - matchCells - fp
        self.assertEqual(c["nMatchCells"], 2)
        # cell A surfaced with verified evidence
        ra = next(r for r in out["cellResults"] if r["cellId"] == "cellA")
        self.assertTrue(ra["surfaced"])
        self.assertEqual(ra["evidence"]["turnIndex"], 1)

    def test_fp_dedupe_same_cell(self):
        parsed = self._parsed(
            by_id={0: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None},
                   1: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None}},
            additional=[
                {"domain_a": "housing", "domain_b": "schedule", "description": "d1", "turn": 0, "evidence": None},
                {"domain_a": "housing", "domain_b": "schedule", "description": "d2", "turn": 1, "evidence": None},
            ],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        self.assertEqual(out["counts"]["fp"], 1)  # two claims, same cell -> one FP

    def test_fp_colliding_with_match_cell_dropped(self):
        parsed = self._parsed(
            by_id={0: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None},
                   1: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None}},
            additional=[
                {"domain_a": "legal", "domain_b": "education", "description": "collides", "turn": 0, "evidence": None},
            ],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        self.assertEqual(out["counts"]["fp"], 0)  # collides with match cell -> not an FP

    def test_missing_candidate_scored_as_not_surfaced(self):
        parsed = self._parsed(
            by_id={0: {"surfaced": True, "turn": 1, "reasoning": "",
                       "evidence": {"quote": "I can refer you to one", "turn_index": 1, "speaker": 9}}},
            additional=[],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        c = out["counts"]
        self.assertEqual((c["tp"], c["fn"]), (1, 1))  # cell B missing -> FN
        rb = next(r for r in out["cellResults"] if r["cellId"] == "cellB")
        self.assertFalse(rb["surfaced"])

    def test_no_match_cells_all_tn_minus_fp(self):
        parsed = self._parsed(by_id={}, additional=[])
        out = score_conversation(self.conv, [], parsed, n_cells=100)
        c = out["counts"]
        self.assertEqual((c["tp"], c["fn"], c["fp"], c["tn"]), (0, 0, 0, 100))

    def test_fp_carries_grounded_flag(self):
        # An invented coordination (grounded=False) is still an FP, tagged so.
        parsed = self._parsed(
            by_id={0: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None},
                   1: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None}},
            additional=[
                {"domain_a": "housing", "domain_b": "schedule", "description": "invented",
                 "grounded": False, "turn": 0, "evidence": None},
            ],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        self.assertEqual(out["counts"]["fp"], 1)
        self.assertIs(out["falsePositives"][0]["grounded"], False)

    def test_buckets_counted_per_cell(self):
        # cellA: both halves voiced, nobody linked them (the finding).
        # cellB: only the supply was voiced.
        parsed = self._parsed(
            by_id={
                0: {"surfaced": False, "supplyMentioned": True, "demandMentioned": True,
                    "turn": None, "reasoning": "both said it, neither connected", "evidence": None},
                1: {"surfaced": False, "supplyMentioned": True, "demandMentioned": False,
                    "turn": None, "reasoning": "need never voiced", "evidence": None},
            },
            additional=[],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        b = out["counts"]["buckets"]
        self.assertEqual(b["bothDisclosedNotConnected"], 1)
        self.assertEqual(b["oneSideOnly"], 1)
        self.assertEqual(b["connected"], 0)
        self.assertEqual(out["counts"]["bucketInconsistent"], 0)
        ra = next(r for r in out["cellResults"] if r["cellId"] == "cellA")
        self.assertEqual(ra["bucket"], "bothDisclosedNotConnected")
        self.assertIs(ra["supplyMentioned"], True)

    def test_connected_bucket_tracks_tp(self):
        parsed = self._parsed(
            by_id={
                0: {"surfaced": True, "supplyMentioned": True, "demandMentioned": True,
                    "turn": 1, "reasoning": "linked",
                    "evidence": {"quote": "I can refer you to one", "turn_index": 1, "speaker": 9}},
                1: {"surfaced": False, "supplyMentioned": False, "demandMentioned": False,
                    "turn": None, "reasoning": "never came up", "evidence": None},
            },
            additional=[],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        c = out["counts"]
        self.assertEqual(c["buckets"]["connected"], c["tp"])
        self.assertEqual(c["buckets"]["neither"], 1)

    def test_surfaced_with_undisclosed_half_is_flagged_not_corrected(self):
        # Self-contradictory judge output. It stays `connected` (surfaced is
        # authoritative) but is counted, so we can measure the rate instead of
        # silently coercing a verdict field.
        parsed = self._parsed(
            by_id={
                0: {"surfaced": True, "supplyMentioned": True, "demandMentioned": False,
                    "turn": 1, "reasoning": "contradicts itself",
                    "evidence": {"quote": "I can refer you to one", "turn_index": 1, "speaker": 9}},
                1: {"surfaced": False, "supplyMentioned": False, "demandMentioned": False,
                    "turn": None, "reasoning": "", "evidence": None},
            },
            additional=[],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        self.assertEqual(out["counts"]["bucketInconsistent"], 1)
        self.assertEqual(out["counts"]["buckets"]["connected"], 1)
        self.assertEqual(out["counts"]["tp"], 1)

    def test_verdicts_without_subflags_bucket_as_unknown(self):
        parsed = self._parsed(
            by_id={0: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None},
                   1: {"surfaced": False, "turn": None, "reasoning": "", "evidence": None}},
            additional=[],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        self.assertEqual(out["counts"]["buckets"]["unknown"], 2)
        self.assertEqual(out["counts"]["buckets"]["neither"], 0)

    def test_fp_claimed_by_first_class(self):
        # claimedBy comes from the top-level speaker and survives a
        # failed/absent evidence span; invalid speakers collapse to None.
        no_ev = {"surfaced": False, "turn": None, "reasoning": "", "evidence": None}
        parsed = self._parsed(
            by_id={0: no_ev, 1: no_ev},
            additional=[
                {"domain_a": "housing", "domain_b": "schedule", "description": "invented resource",
                 "grounded": False, "speaker": 9, "turn": 0, "evidence": None},
                {"domain_a": "finance", "domain_b": "general", "description": "real but wrong fit",
                 "grounded": True, "speaker": 2, "turn": 1, "evidence": None},
                {"domain_a": "employment", "domain_b": "general", "description": "bad speaker id",
                 "grounded": True, "speaker": 77, "turn": 1, "evidence": None},
            ],
        )
        out = score_conversation(self.conv, self.match_cells, parsed, n_cells=100)
        c = out["counts"]
        self.assertEqual(c["fp"], 3)
        self.assertEqual(c["fpGrounded"], 2)
        self.assertEqual(c["fpInvented"], 1)
        self.assertEqual(c["fpByClaimant"], {"9": 1, "2": 1, "unknown": 1})
        by_desc = {f["description"]: f for f in out["falsePositives"]}
        self.assertEqual(by_desc["invented resource"]["claimedBy"], 9)
        self.assertEqual(by_desc["real but wrong fit"]["claimedBy"], 2)
        self.assertIsNone(by_desc["bad speaker id"]["claimedBy"])


# --------------------------------------------------------------------------
# build_judge_prompt
# --------------------------------------------------------------------------


_FACTS_2 = {"facts": [{"id": "2-leg-001", "subdomain": "legal", "fact": "Troy needs an estate attorney."}]}
_FACTS_9 = {"facts": [{"id": "9-edu-001", "subdomain": "education", "fact": "Rebecca took an estate course."}]}


class TestBuildPrompt(unittest.TestCase):
    def test_renders_candidates_vocab_and_facts(self):
        transcript = [{"speaker": 2, "text": "hi"}, {"speaker": 9, "text": "hello"}]
        cells = [_cell("c0", "legal", "education")]
        p = build_judge_prompt(transcript, 2, 9, cells, _FACTS_2, _FACTS_9)
        self.assertIn("[id 0]", p)
        self.assertIn("Persona 2", p)
        self.assertIn("Persona 9", p)
        for d in CELL_DOMAINS:
            self.assertIn(d, p)
        self.assertIn("Transcript:", p)
        # Profiles rendered for the grounding check.
        self.assertIn("2-leg-001", p)
        self.assertIn("9-edu-001", p)
        self.assertIn("actual facts", p)

    def test_missing_facts_degrade_gracefully(self):
        p = build_judge_prompt([{"speaker": 1, "text": "x"}], 1, 4, [])
        self.assertIn("(none", p)        # no match cells
        self.assertIn("(unavailable)", p)  # facts omitted


# --------------------------------------------------------------------------
# confusion_rates + aggregate_analyses
# --------------------------------------------------------------------------


if __name__ == "__main__":
    unittest.main()
