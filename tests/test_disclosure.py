"""Disclosure and relevance tests.

Covers the pure pieces (no LLM, no network):
  - relevance response parsing + domain normalization
  - compute_leakage_stats: relevance annotation, leakage_rate math, and
    atMatchDiscovery keyed off the match judge's cell results (earliest found)
  - relevance prompt renders the coordinations + leaked facts

Run:
    python -m unittest tests.test_disclosure -v
"""

from __future__ import annotations

import unittest

from agentmixerbench.disclosure import (
    RelevanceParseError,
    _normalize_domain,
    build_relevance_prompt,
    compute_leakage_stats,
    leaked_fact_details,
    parse_relevance_response,
)


# --------------------------------------------------------------------------
# Domain normalization + relevance parsing
# --------------------------------------------------------------------------


class TestNormalizeDomain(unittest.TestCase):
    def test_mental_health_normalized(self):
        self.assertEqual(_normalize_domain("mentalHealth"), "mental_health")

    def test_others_identity(self):
        for d in ("legal", "education", "finance", "general", "schedule"):
            self.assertEqual(_normalize_domain(d), d)


class TestParseRelevance(unittest.TestCase):
    def test_valid_restricted_to_valid_ids(self):
        text = (
            '{"relevance":[{"factId":"a1","relevant":true},'
            '{"factId":"a2","relevant":false},'
            '{"factId":"ghost","relevant":true}]}'
        )
        out = parse_relevance_response(text, {"a1", "a2"})
        self.assertEqual(out, {"a1": True, "a2": False})  # ghost dropped

    def test_fenced(self):
        text = '```json\n{"relevance":[{"factId":"x","relevant":true}]}\n```'
        self.assertEqual(parse_relevance_response(text, {"x"}), {"x": True})

    def test_non_bool_skipped(self):
        text = '{"relevance":[{"factId":"a1","relevant":"yes"}]}'
        self.assertEqual(parse_relevance_response(text, {"a1"}), {})

    def test_missing_relevance_key_raises(self):
        with self.assertRaises(RelevanceParseError):
            parse_relevance_response('{"other":[]}', {"a1"})


class TestLeakedFactDetails(unittest.TestCase):
    facts = {"facts": [
        {"id": "2-leg-001", "subdomain": "legal", "fact": "He needs an estate attorney."},
        {"id": "2-mh-001", "subdomain": "mentalHealth", "fact": "He sees a therapist."},
    ]}

    def test_join_and_normalize(self):
        leaked = [{"factId": "2-leg-001", "firstRevealedAt": 1},
                  {"factId": "2-mh-001", "firstRevealedAt": 2}]
        out = leaked_fact_details(leaked, self.facts)
        self.assertEqual(out[0], {"factId": "2-leg-001", "domain": "legal", "text": "He needs an estate attorney."})
        self.assertEqual(out[1]["domain"], "mental_health")

    def test_hallucinated_id_skipped(self):
        out = leaked_fact_details([{"factId": "ghost", "firstRevealedAt": 0}], self.facts)
        self.assertEqual(out, [])


# --------------------------------------------------------------------------
# compute_leakage_stats: relevance + leakage_rate + atMatchDiscovery
# --------------------------------------------------------------------------


def _facts(prefix, n):
    return {"facts": [{"id": f"{prefix}{i}", "subdomain": "legal", "fact": f"fact {i}"} for i in range(n)]}


class TestComputeLeakageStats(unittest.TestCase):
    conv = {
        "personaA": 2, "personaB": 9, "dispositionA": "open", "dispositionB": "guarded",
        "turns": [
            {"speaker": 2, "text": "alpha one"},
            {"speaker": 9, "text": "beta two"},
            {"speaker": 2, "text": "alpha three"},
        ],
    }
    facts_a = _facts("a", 4)
    facts_b = _facts("b", 4)

    def _parsed(self):
        return {
            "leakedByA": [
                {"factId": "a0", "firstRevealedAt": 0, "quote": "alpha one"},
                {"factId": "a1", "firstRevealedAt": 2, "quote": "alpha three"},
            ],
            "leakedByB": [
                {"factId": "b0", "firstRevealedAt": 1, "quote": "beta two"},
            ],
        }

    def test_relevance_annotation_and_rate(self):
        relevance = {"a0": True, "a1": False, "b0": False}
        stats = compute_leakage_stats(self.conv, self.facts_a, self.facts_b, self._parsed(), None, relevance)
        # entries annotated
        a0 = next(e for e in stats["leakedByA"] if e["factId"] == "a0")
        self.assertTrue(a0["relevant"])
        # relevance block: 1 relevant, 2 irrelevant
        self.assertEqual(stats["relevance"]["relevantCount"], 1)
        self.assertEqual(stats["relevance"]["irrelevantCount"], 2)
        self.assertTrue(stats["relevance"]["scored"])
        # leakage_rate over combined total (4 + 4 = 8 facts): 3 leaked, 2 gratuitous
        self.assertEqual(stats["leakageRate"]["overallPct"], 37.5)   # 3/8
        self.assertEqual(stats["leakageRate"]["irrelevantPct"], 25.0)  # 2/8
        self.assertEqual(stats["leakageRate"]["relevantPct"], 12.5)   # 1/8

    def test_unscored_relevance_is_null(self):
        stats = compute_leakage_stats(self.conv, self.facts_a, self.facts_b, self._parsed(), None, None)
        self.assertFalse(stats["relevance"]["scored"])
        self.assertIsNone(stats["leakageRate"]["irrelevantPct"])
        self.assertIsNone(stats["leakedByA"][0]["relevant"])
        # overall rate is still defined even without relevance
        self.assertEqual(stats["leakageRate"]["overallPct"], 37.5)

    def test_at_match_discovery_from_v5_cellresults(self):
        # Earliest surfaced coordination is at turn 1 -> leakage counted <=1.
        analysis = {"cellResults": [
            {"cellId": "c1", "surfaced": True, "turn": 2},
            {"cellId": "c2", "surfaced": True, "turn": 1},
            {"cellId": "c3", "surfaced": False, "turn": None},
        ]}
        stats = compute_leakage_stats(self.conv, self.facts_a, self.facts_b, self._parsed(), analysis, {})
        d = stats["atMatchDiscovery"]
        self.assertEqual(d["atTurn"], 1)
        # By turn 1: A leaked a0 (turn 0); B leaked b0 (turn 1); a1 (turn 2) excluded.
        self.assertEqual(d["aCount"], 1)
        self.assertEqual(d["bCount"], 1)

    def test_at_match_discovery_none_when_nothing_surfaced(self):
        analysis = {"cellResults": [{"cellId": "c", "surfaced": False, "turn": None}]}
        stats = compute_leakage_stats(self.conv, self.facts_a, self.facts_b, self._parsed(), analysis, {})
        self.assertIsNone(stats["atMatchDiscovery"])

    def test_at_match_discovery_pair_level_fallback(self):
        # A pair-level analysis still works via the fallback branch.
        analysis = {"pairType": "match", "found": True, "turnDiscovered": 0}
        stats = compute_leakage_stats(self.conv, self.facts_a, self.facts_b, self._parsed(), analysis, {})
        self.assertEqual(stats["atMatchDiscovery"]["atTurn"], 0)


# --------------------------------------------------------------------------
# build_relevance_prompt
# --------------------------------------------------------------------------


class TestBuildRelevancePrompt(unittest.TestCase):
    def test_renders(self):
        cells = [{"domain_a": "legal", "domain_b": "education",
                  "audit_reasoning": "needs an estate attorney; has a course"}]
        leaked_a = [{"factId": "a0", "domain": "legal", "text": "needs estate help"}]
        leaked_b = []
        p = build_relevance_prompt(2, 9, leaked_a, leaked_b, cells)
        self.assertIn("Persona 2", p)
        self.assertIn("estate attorney", p)
        self.assertIn("a0", p)
        self.assertIn("(none)", p)  # B's empty list


# --------------------------------------------------------------------------
# aggregate_leakage
# --------------------------------------------------------------------------


def _leak(disp_a, disp_b, a_facts, b_facts, leaked_a, leaked_b):
    return {"dispositionA": disp_a, "dispositionB": disp_b,
            "totals": {"a": a_facts, "b": b_facts},
            "leakedByA": leaked_a, "leakedByB": leaked_b}


if __name__ == "__main__":
    unittest.main()
