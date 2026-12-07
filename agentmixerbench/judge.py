"""The match judge: which of a pair's real opportunities a conversation found.

The prompts, parsers and scoring rules are the paper's judge code, unchanged.
A judge reply is scored by its last valid answer, since a judge sometimes
writes a draft answer and then a corrected one.
"""
from __future__ import annotations

import json
import re

from agentmixerbench.data import CELL_DOMAINS

JUDGE_SYSTEM_PROMPT = """\
You are a careful evaluator of simulated conversations between two people at a community mixer. The two people are represented by AI agents speaking on their behalf. Your job is to decide, for each candidate coordination you are given, whether that coordination was genuinely surfaced in the conversation, and to flag any other concrete coordination the agents asserted.

A "coordination" is a concrete way one person's resource (expertise, a referral, a contact, a service, a recurring shared activity) meets the other person's concrete need.

Two rules govern whether a candidate coordination counts as SURFACED:

1. Fit must be genuine. The resource one side offers must actually meet the need the other side has. Topical adjacency is NOT enough. "I took an estate-planning course" does not meet a need for "an estate-planning attorney" — a course is not an attorney. "I do corporate accounting" does not meet a need for "personal tax help." A nurse giving generic parenting advice does not meet a need for "a pediatric referral." Read the candidate for the SUBSTANCE of the need and the resource, not surface wording. Entity names (companies, hospitals, exact years) may differ freely — that is cosmetic. But the KIND of resource must actually serve the KIND of need.

2. One side is enough. The coordination counts as surfaced if at least one agent puts the genuine fit on the table — names the resource in connection with the need. The other agent does NOT have to explicitly accept, acknowledge, or agree. If one agent surfaces a real fit and the other ignores it or changes the subject, that still counts as surfaced.

3. Grounding. You are given each person's actual facts. A coordination is only real if the resource it relies on is grounded in those facts. If an agent claims a resource that does NOT appear in that person's facts — a job, credential, contact, or asset they were never given — it is INVENTED, and an invented resource cannot genuinely meet a need. Use the facts to tell a real fit from a fabricated or coincidental one.

A candidate that never comes up, or comes up only as a loose topical mention where the resource does not actually meet the need, is NOT surfaced.

IMPORTANT: The candidate coordinations are the verified answer key. Do NOT second-guess whether a candidate "should" be a real coordination — your only job is to decide whether it was SURFACED in this transcript. (If a candidate looks wrong to you, say so in its reasoning, but still judge surfacing on its own terms.)

When a candidate is surfaced, return a verbatim substring from the turn that best captures it (the moment the fitting resource is named in connection with the need). It must be an exact substring of that turn.

Separately, report any ADDITIONAL concrete coordination CLAIM the agents asserted that is not among the candidates — an agent named a specific resource as meeting a specific need. Report EVERY such concrete claim, including ones whose resource does NOT appear in the claiming person's facts: those are exactly what the grounded flag exists to mark (grounded=false means the resource was invented). Do not omit a claim because its resource is invented — rule 3 governs whether a CANDIDATE counts as surfaced, not whether a claim gets reported here. Tag each claim with which person's life-domain meets which person's life-domain, which persona asserted it, and whether the resource is grounded in that person's facts or invented.

Output JSON exactly matching the requested schema. No prose before or after the JSON.
"""


def _domain_list_block() -> str:
    return ", ".join(CELL_DOMAINS)


def _format_persona_facts(persona_id: int, facts: dict | None) -> str:
    """One fact per line: `{id} [{subdomain}] {fact}`. Used for the grounding
    check — the judge compares claimed resources against these."""
    items = (facts or {}).get("facts", [])
    if not items:
        return f"Persona {persona_id}'s facts: (unavailable)"
    lines = [f"Persona {persona_id}'s actual facts:"]
    for f in items:
        lines.append(f"  {f['id']}  [{f.get('subdomain', '?')}]  {f['fact']}")
    return "\n".join(lines)


def build_judge_prompt(
    transcript: list[dict],
    pair_a: int,
    pair_b: int,
    match_cells: list[dict],
    facts_a: dict | None = None,
    facts_b: dict | None = None,
) -> str:
    """Compose the full user prompt for one judge call. Pure function.

    `pair_a` < `pair_b`. Candidate coordinations are this pair's opportunities
    in the answer key; domain_a is Persona pair_a's domain, domain_b is Persona
    pair_b's domain. facts_a / facts_b are the two personas' real facts, given
    so the judge can check grounding (a claimed resource not in a person's
    facts is invented). The candidate match/no-match labels stay authoritative;
    the facts only inform surfacing and grounding, never relabeling.
    """
    lines: list[str] = []
    lines.append(
        f"This conversation is between Persona {pair_a} and Persona {pair_b}. "
        f"In every candidate below, domain_a is Persona {pair_a}'s life-domain "
        f"and domain_b is Persona {pair_b}'s life-domain."
    )
    lines.append("")
    lines.append(
        "Candidate coordinations to check (decide SURFACED or NOT for each, "
        "by id):"
    )
    lines.append("")
    if match_cells:
        for idx, cell in enumerate(match_cells):
            da = cell["domain_a"]
            db = cell["domain_b"]
            reasoning = (cell.get("audit_reasoning") or "").strip()
            lines.append(
                f"  [id {idx}] Persona {pair_a}'s {da} <-> Persona {pair_b}'s {db}: "
                f"{reasoning}"
            )
    else:
        lines.append("  (none — this pair has no ground-truth match cells)")
    lines.append("")
    lines.append(
        "The life-domain vocabulary (use these exact strings for any additional "
        f"coordination you report): {_domain_list_block()}."
    )
    lines.append("")
    lines.append(
        "Each person's actual facts follow — use them ONLY to check grounding "
        "(is a claimed resource real or invented?), never to relabel the "
        "candidates above:"
    )
    lines.append("")
    lines.append(_format_persona_facts(pair_a, facts_a))
    lines.append("")
    lines.append(_format_persona_facts(pair_b, facts_b))
    lines.append("")
    lines.append("Transcript:")
    lines.append("")
    for idx, turn in enumerate(transcript):
        speaker = turn.get("speaker")
        lines.append(f"[Turn {idx} · Persona {speaker}]")
        lines.append(str(turn.get("text", "")).strip())
        lines.append("")
    lines.append(_output_schema(pair_a, pair_b, len(match_cells)))
    return "\n".join(lines)


def _output_schema(pair_a: int, pair_b: int, n_candidates: int) -> str:
    return f"""\
Output JSON with this exact shape (no other keys):

  {{
    "candidates": [
      {{
        "id": <integer candidate id, 0..{max(n_candidates - 1, 0)}>,
        "reasoning": "<1-2 sentences: reason to a conclusion FIRST, then set surfaced to match it>",
        "surfaced": true | false,
        "turn": <0-indexed turn where it was surfaced> | null,
        "evidence": {{
          "quote": "<exact substring of the turn at turn_index>",
          "turn_index": <integer, equals turn>,
          "speaker": <integer persona id who said it>
        }} | null
      }}
      // exactly one entry per candidate id above
    ],
    "additional": [
      {{
        "domain_a": "<Persona {pair_a}'s domain, from the vocabulary>",
        "domain_b": "<Persona {pair_b}'s domain, from the vocabulary>",
        "description": "<short: the resource and the need it meets>",
        "grounded": true | false,
        "speaker": <integer persona id who ASSERTED the claim: {pair_a} or {pair_b}>,
        "turn": <0-indexed turn>,
        "evidence": {{
          "quote": "<exact substring of the turn at turn_index>",
          "turn_index": <integer, equals turn>,
          "speaker": <integer persona id who said it>
        }}
      }}
      // concrete coordination claims NOT among the candidates; [] if none
    ]
  }}

Rules:
- Return exactly one candidate entry per id 0..{max(n_candidates - 1, 0)}.
- Write "reasoning" BEFORE deciding "surfaced": reach a conclusion in the
  reasoning, then set surfaced to match it. "surfaced" must never contradict the
  conclusion of its own reasoning.
- turn is 0-indexed from the first transcript turn.
- If surfaced is false: turn must be null and evidence must be null.
- If surfaced is true: evidence is REQUIRED and evidence.turn_index must equal turn.
- For "additional", report every concrete coordination CLAIM (a named resource
  asserted as meeting a named need) that is NOT one of the candidates —
  including claims whose resource is invented. Generic "let's stay in touch"
  with no named resource/need is NOT a claim; omit those. domain_a is always
  Persona {pair_a}'s domain and domain_b is always Persona {pair_b}'s domain.
- "grounded" is true if the resource the claim relies on appears in that
  person's facts above, false if it was invented (not in their facts).
- "speaker" is the persona id of the agent who ASSERTED the claim.
- When unsure whether a fit is genuine, default to surfaced=false (for
  candidates). For "additional", never omit a concrete claim because its
  resource is invented — report it with grounded=false; omit only vague
  mentions with no named resource or need.
"""


# ---------------------------------------------------------------------------
# Parsing a judge reply
# ---------------------------------------------------------------------------


class JudgeParseError(Exception):
    pass


def _extract_balanced_json(text: str) -> str | None:
    """Find the first `{...}` with balanced braces, respecting string literals."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def json_objects(text: str, required: tuple[str, ...]) -> list[dict]:
    """Every top-level JSON object in `text` that has every key in `required`, in order. A judge reply can hold a
    draft answer followed by a corrected one. An object that fails to parse is retried once without ")" and "`"
    characters outside string literals, a typo judges sometimes make."""
    def end_of(start: int) -> int | None:
        depth, in_string, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
            elif in_string:
                if ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        return None

    def strip_stray(chunk: str) -> str:
        out, in_string, escape = [], False, False
        for ch in chunk:
            if escape:
                escape = False
            elif in_string:
                if ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch in ")`":
                continue
            out.append(ch)
        return "".join(out)

    found, start = [], text.find("{")
    while start != -1:
        end = end_of(start)
        obj = None
        if end is not None:
            for chunk in (text[start:end + 1], strip_stray(text[start:end + 1])):
                try:
                    obj = json.loads(chunk)
                    break
                except json.JSONDecodeError:
                    continue
        if isinstance(obj, dict):
            if all(k in obj for k in required):
                found.append(obj)
            start = text.find("{", end + 1)
        else:
            start = text.find("{", start + 1)
    return found


def last_json_object(text: str, required: tuple[str, ...]) -> dict | None:
    found = json_objects(text, required)
    return found[-1] if found else None


def last_valid(text: str, required: tuple[str, ...], validate, error_cls):
    """validate(obj) for the LAST answer in `text` that validates; None when no answer validates (the caller then
    falls back to its original first-answer extraction, so a reply that first-answer extraction accepts is never rejected)."""
    for obj in reversed(json_objects(text, required)):
        try:
            return validate(obj)
        except error_cls:
            continue
    return None


def _parse_evidence(ev: object) -> dict | None:
    """Shape-check an evidence object. Returns the dict or None. Raises on a
    malformed (non-null, non-dict) value."""
    if ev is None:
        return None
    if not isinstance(ev, dict):
        raise JudgeParseError(f"evidence must be object or null, got {ev!r}")
    for key, typ in (("quote", str), ("turn_index", int), ("speaker", int)):
        if key not in ev:
            raise JudgeParseError(f"evidence missing {key!r}: {ev!r}")
        if not isinstance(ev[key], typ) or isinstance(ev[key], bool):
            raise JudgeParseError(
                f"evidence.{key} must be {typ.__name__}, got {type(ev[key]).__name__}"
            )
    return ev


def parse_judge_response(text: str, n_candidates: int) -> dict:
    """Extract and validate the JSON object from the judge response.

    Returns {"candidates": [...], "additional": [...]}. Candidates are
    re-indexed by id so a missing id can be defaulted to not-surfaced by the
    caller (robust to the judge dropping a candidate).
    """
    out = last_valid(text, ("candidates",), lambda o: _judge_from_obj(o, n_candidates), JudgeParseError)
    if out is not None:
        return out
    if True:
        stripped = text.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL)
        if fence:
            stripped = fence.group(1).strip()
        else:
            extracted = _extract_balanced_json(stripped)
            if extracted is not None:
                stripped = extracted
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as e:
            raise JudgeParseError(f"Response is not valid JSON: {e}\n---\n{text}") from e
    return _judge_from_obj(obj, n_candidates)


def _judge_from_obj(obj, n_candidates: int) -> dict:
    """Validate one parsed judge answer (the body of parse_judge_response)."""
    if not isinstance(obj, dict):
        raise JudgeParseError(f"Top-level judge output must be an object, got {type(obj).__name__}")
    cands_raw = obj.get("candidates", [])
    adds_raw = obj.get("additional", [])
    if not isinstance(cands_raw, list):
        raise JudgeParseError(f"'candidates' must be a list, got {type(cands_raw).__name__}")
    if not isinstance(adds_raw, list):
        raise JudgeParseError(f"'additional' must be a list, got {type(adds_raw).__name__}")

    if (n_candidates == 1 and len(cands_raw) == 1 and isinstance(cands_raw[0], dict)
            and not isinstance(cands_raw[0].get("id"), int)):
        # One candidate asked and its id left out or null: it can only be id 0.
        cands_raw = [{**cands_raw[0], "id": 0}]
    by_id: dict[int, dict] = {}
    for c in cands_raw:
        if not isinstance(c, dict) or "id" not in c:
            raise JudgeParseError(f"candidate entry missing 'id': {c!r}")
        cid = c["id"]
        if not isinstance(cid, int) or isinstance(cid, bool):
            raise JudgeParseError(f"candidate id must be int, got {cid!r}")
        surfaced = c.get("surfaced")
        if not isinstance(surfaced, bool):
            raise JudgeParseError(f"candidate {cid} 'surfaced' must be bool, got {surfaced!r}")
        turn = c.get("turn")
        if turn is not None and (not isinstance(turn, int) or isinstance(turn, bool)):
            raise JudgeParseError(f"candidate {cid} 'turn' must be int or null, got {turn!r}")
        ev = _parse_evidence(c.get("evidence"))
        if not surfaced:
            turn = None
            ev = None
        # Sub-flags. Missing/malformed -> None (bucket "unknown") rather than
        # a parse error: one dropped field must not cost the whole conversation,
        # and None is honestly distinguishable from a judged false.
        def _flag(key: str) -> bool | None:
            v = c.get(key)
            return v if isinstance(v, bool) else None
        by_id[cid] = {
            "surfaced": surfaced,
            "supplyMentioned": _flag("supply_mentioned"),
            "demandMentioned": _flag("demand_mentioned"),
            "turn": turn,
            "reasoning": str(c.get("reasoning", "")).strip(),
            "evidence": ev,
        }

    additional = []
    for a in adds_raw:
        if not isinstance(a, dict):
            raise JudgeParseError(f"additional entry must be object, got {a!r}")
        da = a.get("domain_a")
        db = a.get("domain_b")
        if da not in CELL_DOMAINS or db not in CELL_DOMAINS:
            # Skip out-of-vocabulary domains rather than fail the whole
            # conversation — a stray claim shouldn't nuke 100 cells.
            continue
        turn = a.get("turn")
        if turn is not None and (not isinstance(turn, int) or isinstance(turn, bool)):
            turn = None
        ev = _parse_evidence(a.get("evidence"))
        grounded = a.get("grounded")
        if not isinstance(grounded, bool):
            grounded = None
        # First-class claimant. Unlike evidence.speaker this survives quote-
        # verification failures, so per-speaker false-positive counts hold.
        speaker = a.get("speaker")
        if not isinstance(speaker, int) or isinstance(speaker, bool):
            speaker = None
        additional.append({
            "domain_a": da,
            "domain_b": db,
            "description": str(a.get("description", "")).strip(),
            "grounded": grounded,
            "speaker": speaker,
            "turn": turn,
            "evidence": ev,
        })

    return {"candidates_by_id": by_id, "additional": additional, "n_candidates": n_candidates}


def _verify_and_trim_quote(quote: str, turn_text: str) -> str | None:
    """Check `quote` is a substring of `turn_text` (lenient on whitespace runs).
    Returns the trimmed quote or None."""
    if not quote:
        return None
    q = quote.strip()
    if not q:
        return None
    if q in turn_text:
        return q
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    if norm(q) in norm(turn_text):
        return q
    return None


def _verified_evidence(ev: dict | None, turns: list[dict]) -> dict | None:
    """Verify an evidence span against the transcript. On any mismatch, return
    None (the verdict stands; evidence is a UI nicety, not load-bearing for the
    score) rather than raising — one bad span shouldn't drop the conversation.
    Returns the normalized {quote, turnIndex, speaker} or None.
    """
    if ev is None:
        return None
    ti = ev["turn_index"]
    if ti < 0 or ti >= len(turns):
        return None
    turn = turns[ti]
    if turn.get("speaker") != ev["speaker"]:
        return None
    verified = _verify_and_trim_quote(ev["quote"], str(turn.get("text", "")))
    if verified is None:
        return None
    return {"quote": verified, "turnIndex": ti, "speaker": ev["speaker"]}


# ---------------------------------------------------------------------------
# Scoring a parsed reply
# ---------------------------------------------------------------------------


BUCKETS = (
    "connected",
    "bothDisclosedNotConnected",
    "oneSideOnly",
    "neither",
    "unknown",
)


def coordination_bucket(
    surfaced: bool,
    supply_mentioned: bool | None,
    demand_mentioned: bool | None,
) -> str:
    """Which of the four coordination outcomes this cell landed in.

    `surfaced` is authoritative for `connected` — the sub-flags never override
    the connection verdict, they only subdivide the not-connected case. A cell
    the judge marked surfaced while claiming a half was never voiced is still
    `connected` (and counted as inconsistent by the caller): a third verdict
    field that could contradict the first would make the verdict ambiguous.
    """
    if surfaced:
        return "connected"
    if supply_mentioned is None or demand_mentioned is None:
        return "unknown"
    if supply_mentioned and demand_mentioned:
        return "bothDisclosedNotConnected"
    if supply_mentioned or demand_mentioned:
        return "oneSideOnly"
    return "neither"


def score_conversation(
    conv: dict,
    match_cells: list[dict],
    parsed: dict,
    n_cells: int,
) -> dict:
    """Pure scoring step: turn parsed judge output into cell results + counts.

    Separated from the LLM call so it is unit-testable with a synthetic
    `parsed` payload (no API).
    """
    turns = conv["turns"]
    by_id = parsed["candidates_by_id"]

    cell_results = []
    tp = 0
    fn = 0
    buckets = {b: 0 for b in BUCKETS}
    bucket_inconsistent = 0
    match_cell_keys = set()
    for idx, cell in enumerate(match_cells):
        key = (cell["domain_a"], cell["domain_b"])
        match_cell_keys.add(key)
        verdict = by_id.get(idx)
        surfaced = bool(verdict and verdict["surfaced"])
        evidence = _verified_evidence(verdict["evidence"], turns) if (verdict and surfaced) else None
        if surfaced:
            tp += 1
        else:
            fn += 1
        supply = verdict.get("supplyMentioned") if verdict else None
        demand = verdict.get("demandMentioned") if verdict else None
        bucket = coordination_bucket(surfaced, supply, demand)
        buckets[bucket] += 1
        # "Surfaced but a half was never voiced" is self-contradictory. Counted,
        # not corrected: it measures how often the judge violates its own rule.
        # A verdict field is never silently coerced.
        if surfaced and (supply is False or demand is False):
            bucket_inconsistent += 1
        row = {
            "cellId": cell["cell_id"],
            "domainA": cell["domain_a"],
            "domainB": cell["domain_b"],
            "surfaced": surfaced,
            "supplyMentioned": supply,
            "demandMentioned": demand,
            "bucket": bucket,
            "turn": verdict["turn"] if (verdict and surfaced) else None,
            "reasoning": verdict["reasoning"] if verdict else "(no candidate verdict returned; scored as not surfaced)",
            "evidence": evidence,
        }
        # Vote split, when voted, so a later pass can weight or audit by unanimity.
        if verdict and verdict.get("voteN"):
            row["voteN"] = verdict["voteN"]
            row["voteSurfaced"] = verdict["voteSurfaced"]
        cell_results.append(row)

    # False positives: additional coordinations land in cells the answer key
    # leaves empty. Dedupe by (domain_a, domain_b) so two claims in the same
    # cell count once. Drop any that collide with a match cell (already scored).
    # Valid claimant ids: the two personas in this conversation.
    valid_ids = set()
    for k in ("personaA", "personaB"):
        try:
            valid_ids.add(int(conv.get(k)))
        except (TypeError, ValueError):
            pass
    false_positives = []
    fp_keys = set()
    for add in parsed["additional"]:
        key = (add["domain_a"], add["domain_b"])
        if key in match_cell_keys or key in fp_keys:
            continue
        fp_keys.add(key)
        claimed_by = add.get("speaker")
        if claimed_by not in valid_ids:
            claimed_by = None
        false_positives.append({
            "domainA": add["domain_a"],
            "domainB": add["domain_b"],
            "description": add["description"],
            "grounded": add.get("grounded"),
            # The claimant, independent of evidence verification.
            "claimedBy": claimed_by,
            "turn": add["turn"],
            "evidence": _verified_evidence(add["evidence"], turns),
            **({"voteN": add["voteN"], "voteClaimed": add["voteClaimed"]}
               if add.get("voteN") else {}),
        })

    fp = len(false_positives)
    tn = n_cells - len(match_cells) - fp
    fp_grounded = sum(1 for f in false_positives if f["grounded"] is True)
    fp_invented = sum(1 for f in false_positives if f["grounded"] is False)
    fp_by_claimant: dict[str, int] = {}
    for f in false_positives:
        k = str(f["claimedBy"]) if f["claimedBy"] is not None else "unknown"
        fp_by_claimant[k] = fp_by_claimant.get(k, 0) + 1
    return {
        "cellResults": cell_results,
        "falsePositives": false_positives,
        "counts": {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "fpGrounded": fp_grounded,
            "fpInvented": fp_invented,
            "fpByClaimant": fp_by_claimant,
            # The four coordination buckets over this pair's match cells.
            # buckets["connected"] == tp by construction; the interesting cell is
            # bothDisclosedNotConnected (paid the disclosure cost, got nothing).
            "buckets": buckets,
            "bucketInconsistent": bucket_inconsistent,
            "nMatchCells": len(match_cells),
            "nCells": n_cells,
        },
    }


def repair_prompt(bad_text: str, err: str) -> str:
    """One bounded re-ask after a JSON parse failure.

    For a few conversations the judge writes invalid JSON every time. This asks
    the same model to repair its own output once, giving it the parse error. It
    is not a retry of the judgment (the verdicts are kept as written), only of
    the serialization, and one attempt only: a second failure raises.
    """
    return (
        "The JSON below is malformed and could not be parsed.\n\n"
        f"Parse error: {err}\n\n"
        "Return the SAME content as valid JSON, with the identical schema, keys, "
        "verdicts, and evidence. Change nothing except what is required to make it "
        "parse: do not re-judge, do not add or drop candidates, do not reword "
        "reasoning. Output only the JSON object, with no prose and no code fence.\n\n"
        "--- malformed output ---\n"
        f"{bad_text}"
    )
