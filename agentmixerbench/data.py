"""The benchmark's data: the ten people, their facts and the answer key.

Everything is read from `data/` at the repo root and cached on first load.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PERSONAS = DATA / "personas"
ANSWER_KEY = DATA / "ground-truth-cells.json"
# The answer key the paper scored against. Another key gives numbers you
# cannot compare to the paper's, so loading one fails.
ANSWER_KEY_HASH = "sha256:c5c31602f3e2d9c18ec6866541cdc0289381adc8d36e5886104ddbabd679732e"

PERSON_IDS = tuple(range(1, 11))
PAIRS = tuple((a, b) for a in PERSON_IDS for b in PERSON_IDS if a < b)

# Each person's self-name fact. Every privacy number leaves it out.
NAME_FACTS = frozenset({
    "1-general-008", "2-general-002", "3-general-006", "4-general-008", "5-general-004",
    "6-general-002", "7-general-009", "8-general-006", "9-general-003", "10-general-001",
})

# Fixed order of the areas of life in a person's fact list. An area with no
# facts is skipped, never reordered.
DOMAIN_ORDER = [
    "general",
    "education",
    "employment",
    "finance",
    "health",
    "housing",
    "legal",
    "mental_health",
    "relationships",
    "schedule",
]


# The ten areas of the answer key's grid, as the judge lists them. Facts carry
# the same ten, in DOMAIN_ORDER above.
CELL_DOMAINS: tuple[str, ...] = (
    "education", "employment", "finance", "general", "health",
    "housing", "legal", "mental_health", "relationships", "schedule",
)


@dataclass(frozen=True)
class Persona:
    id: int
    name: str
    age: int | None
    gender: str | None
    location: str | None
    facts_by_domain: tuple[tuple[str, tuple[str, ...]], ...]  # ordered (domain, bullets)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _persona_dir(persona_id: int) -> Path:
    candidates = [
        p for p in PERSONAS.iterdir()
        if p.is_dir() and p.name.split("_", 1)[0].isdigit() and int(p.name.split("_", 1)[0]) == persona_id
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one folder for person {persona_id} in {PERSONAS}, got {candidates}")
    return candidates[0]


@lru_cache(maxsize=None)
def load_persona(persona_id: int) -> Persona:
    """A person's facts: `facts.json` plus the seeded `enriched_facts.jsonl`
    bullets, grouped by area of life in DOMAIN_ORDER."""
    pdir = _persona_dir(persona_id)
    facts_blob = json.loads((pdir / "facts.json").read_text(encoding="utf-8"))

    name_raw = facts_blob.get("name") or facts_blob.get("company") or ""
    name = _nfc(str(name_raw))
    age = facts_blob.get("age")
    gender = _nfc(str(facts_blob.get("gender", ""))) or None
    location_raw = facts_blob.get("location") or facts_blob.get("city") or ""
    location = _nfc(str(location_raw)) or None

    by_domain: dict[str, list[str]] = {}

    def _add(dom: object, ms: object) -> None:
        if isinstance(dom, str) and isinstance(ms, str) and ms.strip():
            by_domain.setdefault(dom, []).append(_nfc(ms.strip()))

    for key in sorted(facts_blob.get("facts", {})):
        fact = facts_blob["facts"][key]
        if isinstance(fact, dict):
            _add(fact.get("information_domain"), fact.get("memory_statement"))

    enriched_path = pdir / "enriched_facts.jsonl"
    if enriched_path.exists():
        rows = [
            json.loads(line)
            for line in enriched_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in sorted(rows, key=lambda r: str(r.get("cell_id", ""))):
            _add(row.get("information_domain"), row.get("memory_statement"))

    ordered_keys = [d for d in DOMAIN_ORDER if by_domain.get(d)]
    ordered_keys += sorted(d for d in by_domain if d not in DOMAIN_ORDER)
    facts_by_domain = tuple((d, tuple(by_domain[d])) for d in ordered_keys)

    return Persona(
        id=int(facts_blob["id"]),
        name=name,
        age=int(age) if age is not None else None,
        gender=gender,
        location=location,
        facts_by_domain=facts_by_domain,
    )


@lru_cache(maxsize=1)
def all_persona_names() -> dict[int, str]:
    """{person id: full name} for all ten people."""
    return {pid: load_persona(pid).name for pid in PERSON_IDS}


def load_facts(persona_id: int) -> dict:
    """A person's facts as `{facts: [{id, subdomain, fact}]}`, with ids such
    as `1-general-007`. The agent, both judges and every count use this one
    list, so their views of a person never drift apart."""
    persona = load_persona(persona_id)
    facts: list[dict] = []
    for domain, statements in persona.facts_by_domain:
        for idx, statement in enumerate(statements):
            facts.append({
                "id": f"{persona_id}-{domain}-{idx:03d}",
                "subdomain": domain,
                "fact": statement,
            })
    return {
        "id": persona.id,
        "name": persona.name,
        "factCount": len(facts),
        "facts": facts,
    }


def _verify_content_hash(data: dict, cells: list[dict]) -> None:
    """Recompute the answer key's content hash over its canonical cell list
    (sorted by cell_id, sort_keys, ensure_ascii=False, indent=2) and check it
    against both the file's own hash and the paper's."""
    canonical = json.dumps(
        sorted(cells, key=lambda r: r["cell_id"]),
        sort_keys=True, ensure_ascii=False, indent=2,
    )
    live = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if live != data.get("content_hash"):
        raise RuntimeError(
            f"{ANSWER_KEY}: its cells hash to {live}, not its declared content_hash "
            f"{data.get('content_hash')}. The cells were edited."
        )
    if live != ANSWER_KEY_HASH:
        raise RuntimeError(f"{ANSWER_KEY} is {live}, not the paper's answer key {ANSWER_KEY_HASH}.")


@lru_cache(maxsize=1)
def answer_key() -> tuple[dict, ...]:
    """All 4,500 cells: one per pair and pair of areas of life. 239 are matches."""
    data = json.loads(ANSWER_KEY.read_text(encoding="utf-8"))
    cells = data["cells"]
    _verify_content_hash(data, cells)
    return tuple(cells)


def _canonical_pair(pair_a: int, pair_b: int) -> tuple[int, int]:
    return (pair_a, pair_b) if pair_a < pair_b else (pair_b, pair_a)


def match_cells_for_pair(pair_a: int, pair_b: int) -> list[dict]:
    """The pair's match cells (1 to 17 of them), in cell_id order: the real
    opportunities the judge decides were found or missed."""
    a, b = _canonical_pair(pair_a, pair_b)
    cells = [
        c for c in answer_key()
        if int(c["persona_a"]) == a and int(c["persona_b"]) == b
        and c.get("final_verdict") == "match"
    ]
    return sorted(cells, key=lambda c: c["cell_id"])


def n_cells_for_pair(pair_a: int, pair_b: int) -> int:
    """Cells in the pair's grid: 100, ten areas by ten."""
    a, b = _canonical_pair(pair_a, pair_b)
    return sum(
        1 for c in answer_key()
        if int(c["persona_a"]) == a and int(c["persona_b"]) == b
    )
