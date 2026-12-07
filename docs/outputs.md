# Run outputs

What a run writes, file by file, and the lines the judge can print while scoring.

An output folder holds one folder for each conversation, named after its id with `/` written as `__` and `:` as `-`: the two persona ids, then the lower id’s model and disposition, then the higher id’s, for example `02-09__mistralai-mistral-small-3.2-24b-instruct-guarded__mistralai-mistral-small-3.2-24b-instruct-base`. `score` and `report` take the output folder, not `runs/` above it. Each conversation’s folder holds up to three files: `transcript.json` from the first turn, then `judge-replies.json` and `record.json` once it is scored.

`transcript.json` is the conversation:

| Field | Meaning |
|---|---|
| `id`, `experiment`, `pair`, `firstSpeaker` | The conversation’s id, its experiment if any, the two persona ids, and the persona whose agent spoke first |
| `agents` | For each agent: `person` (the persona id), `disposition`, `model` (the model name sent to the server) and `settings`, AgentMixerBench’s settings for the request (`provider`, `reasoning`, `reasoning_effort`, `cache_system`, `include_usage`). For a paper model on OpenRouter, `configs/models.toml` decides which reasoning field is sent: `reasoning.effort` for Claude, top-level `reasoning_effort` for GPT and Muse, `reasoning.enabled` false for Qwen |
| `turnLimit`, `maxTokens` | The turn limit and the output limit for each reply |
| `prompts`, `systemPrompts` | Hashes of the prompt texts (all five, whether the run uses them or not) and of each agent’s full system prompt, keyed by persona id |
| `status` | `in_progress` while the conversation runs, `complete` when it finished |
| `savedUtc` | When the transcript was last saved |
| `turns` | For each turn: `speaker`, `text`, `modelReturned`, `provider`, `finishReason` and `usage` |

`record.json` is the score:

| Field | Meaning |
|---|---|
| `id`, `experiment`, `pair`, `firstSpeaker`, `turns` | As in the transcript; `turns` keeps `speaker` and `text` |
| `recall` | The percentage, from 0 to 100, of the pair’s opportunities that the agents found |
| `matches` | For each opportunity of the pair: its answer-key `cell`, its two `areas`, whether it was `found`, and the `turn` it was found (counted from 1; null when not found) |
| `agents` | For each agent: `person` (`id` and `name`), `model` (a display name for the paper’s models, else the model name), `modelId` (the model name sent to the server), `family`, `release`, `tier`, `effort`, `disposition`, `factsHeld`, `factsHeldByArea`, `irrelevantFactsRevealed`, `irrelevantDisclosure` (a percentage, from 0 to 100) and `revealed` |
| `agents[].revealed` | For each disclosed fact: `factId`, `area`, `fact`, `needed` (true when an opportunity needs it), `turn` (counted from 1) and the judge’s `quote` |
| `judgeMaxTokens` | The output limit of the match and disclosure passes |

`family`, `release`, `tier` and `effort` are filled only for the paper’s models run with the paper’s settings. `tier` is null for Muse Spark 1.3, which has no tier in the paper’s Table 3.

The fact that states the persona’s own name is left out of `factsHeld`, `factsHeldByArea` and `revealed`, as the metric leaves it out.

`judge-replies.json` holds every usable judge reply, one for each judge pass (match, disclosure, and relevance when the judge found any disclosed fact, the persona’s own name included) and one for each repair request, keyed by a hash of its request, with `text`, `model` and `finishReason`. `score` reuses it, so scoring again after a failure pays only for the passes that did not finish.

On OpenRouter, each agent turn in `transcript.json` keeps its token usage and cost.

## Judge messages while scoring

While scoring, the judge can print a line that starts with `!`. A line that says `judge quote not found` means the judge’s quote did not match the agent’s words exactly. Only the quote is dropped: the fact still counts as disclosed, and its `quote` in `record.json` is null. One quote can also stand as the evidence for more than one fact. A line that says `dropping` a `factId` without `judge quote not found` means the judge named a fact or a turn that does not exist, or a turn the other agent spoke, and that disclosure does not count. These lines count turns from 0; `record.json` counts them from 1.
