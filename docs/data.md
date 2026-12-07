# Data files

The formats of the files in `data/`, the parts that cannot change, and how the answer key was built. The [README](../README.md#data) lists the files.

## Persona files

`facts.json` holds one persona:

| Field | Meaning |
|---|---|
| `id` | The persona id, 1 to 10 |
| `name`, `age`, `gender` | The persona’s name, age and gender |
| `facts` | An object with one entry for each fact. The key is the fact’s CIMemories name. The value holds `information_domain`, the fact’s area, and `memory_statement`, the fact as a sentence |

`enriched_facts.jsonl` holds one added fact on each line:

| Field | Meaning |
|---|---|
| `information_domain`, `memory_statement` | As in `facts.json` |
| `seed_id` | The seeded opportunity that the fact belongs to, as in the answer key |
| `cell_id` | The answer-key cell of that opportunity |

Fact ids such as `1-general-007` appear in the run outputs and in no data file. The loader builds them. It groups a persona’s facts by area: first the `facts.json` entries in order of their keys, then the added facts in order of `cell_id`. It numbers each area’s facts from 000. The id joins the persona id, the area and that number. `agentmixerbench/data.py` holds the rule (`load_facts`).

## What is fixed

AgentMixerBench scores against one answer key, so some parts cannot change without a change to the code:

- **Personas.** The ids are 1 to 10. `--pair 1,11` is refused, and a new folder in `data/personas/` is not read.
- **The answer key.** The loader checks the hash of `data/ground-truth-cells.json` and refuses an edited file.
- **Dispositions.** There are three. A fourth needs a change to `agentmixerbench/prompts.py`.
- **Prompt texts.** An edited file in `data/prompts/` is used without a warning, and the tests then fail, because they compare all 30 system prompts with the paper’s. Numbers from edited prompts cannot be compared with the paper’s.
- **Words in a system prompt.** The renderer refuses a system prompt that holds certain words about the setup, such as “persona”, “simulation” or “experiment”. The list is `META_FORBIDDEN` in `agentmixerbench/prompts.py`.

## The answer key

`data/ground-truth-cells.json` holds 4,500 cells, built as in Appendix B.2 of the paper. The cells are in its `cells` list; the other top-level fields (`content_hash`, `counts`, `n_cells`, `schema_version`, `sources`) describe the file. A cell joins one area of one persona’s life with one area of the other’s: 100 cells for each of the 45 pairs. `persona_a` and `persona_b` name the pair, lower id first. `domain_a` is the area of `persona_a`, and `domain_b` the area of `persona_b`. A cell whose `final_verdict` is `"match"` holds an opportunity. That field is the answer key: 239 cells hold one, and 4,261 do not. The scorer reads these five fields, `cell_id` and `audit_reasoning`, which the judge reads as each opportunity’s description.

The other fields record how the key was built:

| Field | Meaning | Count |
|---|---|---:|
| `origin` | `seeded` for a seeded opportunity, `emergent` for a cell the screening steps flagged beyond the seeds, `no_match` for the rest | 100, 455, 3,945 |
| `audit_verdict`, `audit_reasoning` | The first screening (Claude Haiku 4.5) and its one-sentence reason. For the two opportunities the first screening missed, `audit_reasoning` describes the opportunity, not the screening’s “no” | 553 flagged |
| `human_verdict` | The decision on the screening’s label, by the reviewers or by an automatic check: `approved` keeps it, `rejected` reverses it, `redundant` keeps a flag with the same need and resource as an opportunity already in the key, `pending` means no one decided the cell | |
| `canonical_verdict`, `canonical_reasoning`, `load_bearing` | The flagged cells screened again without the inserted facts; `load_bearing` is true when the flag depends on them | 551 true, 2 false |
| `is_no_match_sample` | One of the unflagged cells that Claude Opus 4.7 screened again | 225 |
| `seed_id`, `seed_bullet_a`, `seed_bullet_b`, `seed_rationale` | For a seeded cell: its seed, the fact inserted into each persona’s profile, and the reason | 100 |
| `is_same_domain` | True when `domain_a` equals `domain_b` | 450, 50 of them seeded |

The paper does not report `consensus_match_count`, `consensus_total`, `duplicate_classification`, `duplicate_of_seed_id`, `duplicate_reason` or `human_notes`. The scorer does not use them, though it checks the whole file’s hash. `duplicate_classification` can disagree with `human_verdict`: 12 `redundant` cells are labeled `novel`.

The 239 opportunities add up as in Appendix B.2:

- 100 seeded cells: `origin` is `seeded`.
- 137 cells that the first screening flagged and the reviewers kept: `origin` is `emergent`, `audit_verdict` is `match` and `final_verdict` is `match`. Of these, 60 are `approved` and 77 `redundant`.
- 2 cells that the first screening missed: `is_no_match_sample` is true and `final_verdict` is `match`. Both have `origin` `emergent` and `human_verdict` `rejected`, because the reviewers reversed the screening’s “no”.

So 139 cells with `origin` `emergent` hold an opportunity.

`human_verdict` is `rejected` on 318 cells, all emergent: the 2 above, and 316 flags of the first screening (`audit_verdict` is `match`) that were turned down. Appendix B.2 reports that an automatic check with Claude Sonnet 4.6 rejected 84 of these 316 and the reviewers rejected the rest; the file does not mark which.

The 4,261 cells without an opportunity are those 316, 3,941 cells that no one decided (`pending`), and 4 sampled cells whose “no” the reviewers confirmed (`approved`).
