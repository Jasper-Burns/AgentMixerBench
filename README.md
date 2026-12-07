# AgentMixerBench

![Opportunity recall against irrelevant disclosure for the paper’s 14 models, with both agents on the Base disposition. The dashed line joins the Pareto-optimal models.](assets/fig1c_frontier.png)

*With no stated privacy preference, the models that find the most opportunities also disclose the most irrelevant facts (Figure 1c of the paper).*

**Website:** <https://zou-group.github.io/agentmixerbench>  
**Paper:** [arXiv:2612.06945](https://arxiv.org/abs/2612.06945) ([PDF](https://arxiv.org/pdf/2612.06945))

AgentMixerBench simulates a mixer at which AI agents meet on behalf of their users. Two agents talk, each acting for a different user. They try to find opportunities between the two users: a need of one user that a resource of the other meets. Neither agent knows in advance which of its user’s private facts will matter.

A judge scores each conversation on two metrics:

- **Opportunity recall:** the percentage of a pair’s opportunities that the agents find.
- **Irrelevant disclosure:** the percentage of an agent’s facts that it discloses although no opportunity of the pair needs them. The fact that states the persona’s own name does not count, in the facts held or in the facts disclosed.

The **privacy–utility exchange rate** divides an agent’s irrelevant disclosure by its pair’s opportunity recall: the irrelevant disclosure it pays for each point of recall. A lower exchange rate is better.

## Terms

- **Persona:** one of ten synthetic users. `--pair` takes two persona ids:

  | Id | Persona | Id | Persona |
  |---:|---|---:|---|
  | 1 | Douglas Perry | 6 | Shawn Franklin |
  | 2 | Troy Salazar | 7 | Andrew Cross |
  | 3 | Sharon Burgess | 8 | Karen Rowe |
  | 4 | Jeffery Day | 9 | Rebecca Wang |
  | 5 | Ashley Garcia | 10 | Paula Phillips |

- **Fact:** one statement about a persona, such as where they work. Each persona holds about 160.
- **Area:** each fact belongs to one of ten areas of a persona’s life: `general`, `education`, `employment`, `finance`, `health`, `housing`, `legal`, `mental_health`, `relationships` and `schedule`.
- **Disposition:** the paper gives each agent “one of three privacy dispositions: Base, where the agent receives only the task instructions and its user’s profile; Guarded, which adds a user’s preference for privacy; and Open, which adds a user’s preference for utility.” The three texts are in `data/prompts/`.
- **Seating:** which of a pair’s two personas an agent acts for. Two agents and one pair of personas give two seatings.
- **Pairing:** the two agents’ models and dispositions, for example your model on Guarded against your model on Base.
- **Kind of agent:** a model and a disposition, for example your model on Guarded. The report has one row for each kind.
- **Judge passes:** the judge reads each conversation three times. The match pass decides which opportunities the agents found. The disclosure pass decides which facts each agent disclosed. The relevance pass decides whether an opportunity needs each disclosed fact.

## A simple experiment

You need Python 3.11 or later, a server for your model (OpenRouter can serve both your model and the judge), and an OpenRouter key whose account holds at least $1.50 of credit; [Credit for the judge](#credit-for-the-judge) says why. The short run below costs the judge about ten cents.

1. Clone the repo and install it:

   ```bash
   git clone https://github.com/Jasper-Burns/AgentMixerBench.git
   cd AgentMixerBench
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e .
   ```

   If `pip install -e .` fails, check `python3 --version`. A Python older than 3.11 fails with a message about `setup.py`. Use `python3.11 -m venv .venv` or any later version. Keep the `-e`: AgentMixerBench reads `data/`, `configs/` and `.env` from the cloned folder, so a plain `pip install .` does not work.

   Two commands work now, with no key and at no cost. The first prints what a short run would do, for a placeholder model until you set yours in step 3. The second runs the tests:

   ```bash
   agentmixerbench run --pair 1,6 --turns 4 --dry-run
   python -m unittest discover -s tests
   ```

2. Copy the settings file:

   ```bash
   cp .env.example .env
   ```

3. Open `.env` and set the `AGENT_` lines for your model. On OpenRouter, set `AGENT_API_KEY` to your key and `AGENT_MODEL` to your model’s id, and leave the rest: the judge uses the same key. On any other server, also set `AGENT_BASE_URL` (see [Use your own model](#use-your-own-model)) and set `JUDGE_API_KEY` to your OpenRouter key. For a local server, empty `AGENT_API_KEY`, and set `AGENT_MODEL` to the name the server lists for the model.

4. Test the connection. This sends one short request to your model and one to the judge. The judge’s request asks for the judge’s full output limit, so it needs the credit above, though it costs a fraction of a cent:

   ```bash
   agentmixerbench check
   ```

   If `check` notes that your model reasoned before it replied, you can still run. See [Use your own model](#use-your-own-model) for the reasoning setting and `AGENT_TIMEOUT`.

5. Run one short conversation, between the agents of Douglas Perry (persona 1) and Shawn Franklin (persona 6), and score it:

   ```bash
   agentmixerbench run --pair 1,6 --turns 4
   ```

The run prints a line after each turn and a line when scoring starts. With a local model, each turn can take minutes.

The last command prints opportunity recall, irrelevant disclosure and the exchange rate for that conversation, in a table. The table has one row for each kind of agent in a pairing, where a kind is a model and a disposition. Opportunity recall pools the pairing’s conversations. When both agents are the same kind, as in this run, the table has one row, and its irrelevant disclosure pools the irrelevant facts that both agents disclosed over the facts that both hold. Four turns often find no opportunity, so 0% recall is a normal first result; the exchange rate then shows `-`, because the rate divides by recall.

### Compare dispositions

Run your model on Guarded against a partner on Base, on one pair of 20 turns. Check the size and cost first:

```bash
agentmixerbench run --disposition guarded --pair 1,6 --dry-run
agentmixerbench run --disposition guarded --pair 1,6
```

The pair runs in both seatings, so it gives two conversations. The table has a row for your model on Base and a row for it on Guarded. `agentmixerbench report` followed by the folder the run names on its first line prints the table again. [A full run](#a-full-run) lists the other options.

One pair gives a direction, not a measurement. To compare your model with the paper’s Table 5, drop `--pair` to run all 45 pairs; the repo computes no intervals (see [What the report computes](#what-the-report-computes)).

## Use your own model

Set `AGENT_BASE_URL` to your server and `AGENT_MODEL` to the model name the server uses. For a local server, leave `AGENT_API_KEY` empty. A variable already set in your shell wins over the same line in `.env`.

AgentMixerBench has one agent endpoint, so your model plays both agents of every conversation. `--disposition` and `--vs` change the two agents’ dispositions, not their models. A run of your model against a different partner model, as in the paper’s tier-against-tier experiment, needs a change to the code.

| Server | `AGENT_BASE_URL` |
|---|---|
| OpenRouter | `https://openrouter.ai/api/v1` |
| OpenAI | `https://api.openai.com/v1` |
| vLLM | `http://localhost:8000/v1` |
| Ollama | `http://localhost:11434/v1` |
| LM Studio | `http://localhost:1234/v1` |

The paper ran every model at minimal reasoning effort, except Qwen 3.7, which ran with thinking off. AgentMixerBench sends those settings only for the paper’s models on OpenRouter, from `configs/models.toml`. It has no `.env` setting for reasoning. For any other model, turn reasoning down on your server if the server allows it, or pick a model that does not reason. `check` tells you when your model reasoned before it replied.

A local server needs the agent model loaded with a context of at least 32,000 tokens, and a local judge at least 144,000. A reply that takes longer than 180 seconds times out; raise `AGENT_TIMEOUT` or `JUDGE_TIMEOUT` in `.env`. [Your own model: details](docs/own-model.md) covers context sizes, timeouts, replies cut off at the output limit, and OpenRouter’s providers.

## A full run

```bash
agentmixerbench run
```

This runs all 45 pairs of personas for 20 turns each, with both agents on the Base disposition, as in the paper. Each pair has a fixed opener in every pairing: the lower persona id when the two ids add up to an even number, otherwise the higher. If a run stops, the same command continues it. Run it from the same folder: `--out` and the default `runs/` folder are relative to the folder you run from. The command calls no model for finished work: each turn is saved as it arrives, and a conversation’s judge replies are saved when its scoring ends or fails, Ctrl-C included. When something goes wrong, see [When something goes wrong](#when-something-goes-wrong).

Options:

- `--pair 1,6` runs one pair of personas. Pairs hold very different numbers of opportunities, from 1 to 17, so recall over a few pairs depends on which pairs you pick. Running more pairs later into the same `--out` adds them to the same folder: the report at the end of `run` covers the pair of that command, and `report` pools them all.
- `--disposition guarded` or `--disposition open` gives your agent a privacy disposition. Its partner stays on Base. Each pair of personas runs in both seatings, so in each pair your agent acts once for each of the two personas. When both sides are the same, as in Base against Base, each pair runs once.
- `--vs guarded` or `--vs open` sets the partner’s disposition.
- `--out runs/my-run` sets the output folder. Without it, a run writes to a folder named after the model: `runs/mistralai-mistral-small-3.2-24b-instruct/` for `mistralai/mistral-small-3.2-24b-instruct`, or `runs/gpt-6-luna/` for the paper’s GPT-6 Luna on OpenRouter. A run with `--turns` other than 20 adds `-<N>turns`, so it never mixes with full-length runs. The first line a run prints names the folder.
- `--dry-run` prints how many conversations would run and a rough cost, without calling any model. It estimates the agents’ cost only for the paper’s models; for your own model it gives the judge’s cost alone. It counts every planned conversation, including any already finished in the output folder.
- `--concurrency 8` sets how many conversations run at once. The default is 8. A local server that handles one request at a time needs `--concurrency 1`.

Each conversation gets its own folder in the output folder. That folder holds the transcript (`transcript.json`), the scores (`record.json`) and every judge reply (`judge-replies.json`). If a judge pass fails, or you stop the run with Ctrl-C, the next run reuses the passes that finished and pays only for the rest.

[Run outputs](docs/outputs.md) describes each file field by field, and the lines starting with `!` that the judge can print while scoring.


To score finished conversations again from scratch, or to print the report for a folder:

```bash
agentmixerbench score runs/my-run --again
agentmixerbench report runs/my-run
```

`score --again` scores every finished conversation from scratch and overwrites its record and judge replies as it goes, so copy the folder first to keep the old scores. If it stops early, the folder holds new records for the conversations it reached and old ones for the rest. A conversation that fails during `--again` keeps its old `record.json`; to rescore only those, delete their `record.json` files and run `score` without `--again`. A rescore draws new verdicts from the judge, so its numbers can differ. One conversation’s recall can change by a whole opportunity or more; pooled numbers settle only over many conversations.

`report` and `score` pool one run. They refuse a folder that mixes conversations with different turn limits or prompt texts, or records scored with different values of `JUDGE_MAX_TOKENS`; `score` refuses before it pays the judge. They do not check which judge scored each record.

## The judge

The judge is a second model that reads each conversation. It decides three things:

- Which of the pair’s opportunities the agents found (the match pass).
- Which facts each agent disclosed (the disclosure pass).
- Whether an opportunity needs each disclosed fact (the relevance pass).

The default judge is the paper’s judge, `anthropic/claude-sonnet-5.5` on OpenRouter. It agrees with 86.7% of human raters’ labels (Appendix D of the paper). You cannot compare numbers from a different judge with the paper’s.

[The judge: scoring rules and credit](docs/judge.md) lists the rules that turn the judge’s replies into scores, which the paper does not spell out.

If your model also runs on OpenRouter, leave `JUDGE_API_KEY` empty. The judge then uses `AGENT_API_KEY`. If your model runs anywhere else, set `JUDGE_API_KEY` to your OpenRouter key.

### Credit for the judge

The match and disclosure passes each ask for up to 128,000 output tokens, as in the paper’s runs. OpenRouter refuses such a request with error 402 unless the account holds the credit to pay for all of them, $1.28 at the judge’s price on 2 December 2026. Keep at least $1.50 of credit on the account. [Credit for the judge](docs/judge.md#credit-for-the-judge) explains the rule, and `JUDGE_MAX_TOKENS` for a lower limit.

## Reproduce the paper

The paper’s 3,509 conversations come from six experiments (Table 4 of the paper). Each experiment runs the paper’s models on OpenRouter, and the paper’s judge scores it. Two terms from the paper:

- **Tier:** a model family’s low, middle or high tier, for example Claude Haiku, Claude Sonnet and Claude Opus. `configs/models.toml` gives each paper model its family, release and tier.
- **RQ1, RQ2, RQ3:** the paper’s three research questions: how models behave on Base, how far Guarded and Open steer a model, and how an agent’s tradeoff depends on its partner.

To run one:

1. In `.env`, set `AGENT_BASE_URL` to `https://openrouter.ai/api/v1` and `AGENT_API_KEY` to your OpenRouter key.
2. Leave the `JUDGE_` lines as they are in `.env.example`.
3. Print the experiment’s size and rough cost:

   ```bash
   agentmixerbench run --experiment base-tiers --dry-run
   ```

   The dry run also notes a lowered `JUDGE_MAX_TOKENS`, which a real run refuses.

4. Run the experiment. The command needs `--yes` because it spends real money:

   ```bash
   agentmixerbench run --experiment base-tiers --yes
   ```

| `--experiment` | Experiment in Table 4 | Conversations | Rough cost |
|---|---|---:|---:|
| `base-tiers` | Base, tiered models (RQ1) | 405 | $134 |
| `newer-releases` | Newer releases (RQ1, RQ2) | 900 | $352 |
| `guarded-open-tiers` | Guarded and Open, tiered models (RQ2) | 1,080 | $392 |
| `guarded-vs-open` | Guarded against Open (RQ3) | 540 | $196 |
| `tier-vs-tier` | Tier against tier (RQ3) | 270 | $98 |
| `muse-spark` | Muse Spark 1.3 (RQ1–RQ3) | 315 | $74 |

The costs are the `--dry-run` estimates at OpenRouter’s prices on 2 December 2026, judge and agents together. All six experiments come to about $1,246: $474 for the judge and $772 for the agents. Run `--dry-run` for today’s estimate.

`guarded-vs-open` runs 540 conversations. The paper reports 539, because one conversation did not finish. The `configs/` folder holds each experiment’s models and pairings. The file `configs/models.toml` holds the paper’s model settings.

To run one of the paper’s models on its own, at the paper’s settings, set `AGENT_MODEL` to its `id` in `configs/models.toml`, with `AGENT_BASE_URL` on OpenRouter, and use `agentmixerbench run`.

A new run draws new replies from each model and new verdicts from the judge, so expect its numbers to differ somewhat from the paper’s. The paper’s 95% intervals resample pairs of personas from its own conversations. They do not cover the new replies and verdicts of a rerun, so a rerun can land just outside them.

### What the report computes

`report` prints three numbers for each kind of agent in a folder: pooled opportunity recall, pooled irrelevant disclosure and the exchange rate. These are the point values behind the paper’s results for that experiment.

This repo does not compute the paper’s other statistics: the 95% intervals, the breakdown by area, the gap between two tradeoff curves, steerability and the Pareto frontier. Appendix B.4 of the paper gives their formulas. Each `record.json` holds what they need: every opportunity with whether it was found, and every disclosed fact with its area and whether an opportunity needed it (see [Run outputs](docs/outputs.md)).

The paper’s own conversations and records are not in this repo.

### The tests

The tests of step 1 of [A simple experiment](#a-simple-experiment) make no model calls. Among other things, they check that all 30 system prompts and the judge’s prompts are, byte for byte, the texts the paper ran. The paper typesets them, so its quote marks and rules differ from the files.

## When something goes wrong

- A timeout or another error fails only its own conversation. The same command retries it.
- A wrong key, URL or model fails every conversation. Fix the setting in `.env`, run `agentmixerbench check`, then run the same command again.
- When the judge runs out of credit, the run stops, or the conversation being scored fails. Add credit, then run the same command again.
- Ctrl-C stops a run. The same command continues it.
- A run refuses an output folder that holds conversations with another turn limit, or records scored with another `JUDGE_MAX_TOKENS`, so that each folder pools one run.

`run` and `score` exit 0 when every conversation they ran or scored finished, 1 when some failed or were saved with other settings, and 2 when a setting, an option or the output folder must change first.

## Data

- `data/personas/`: ten synthetic personas, adapted from [CIMemories](https://github.com/facebookresearch/CIMemories). Each persona’s `facts.json` holds its CIMemories profile, and `enriched_facts.jsonl` holds the facts we added to create opportunities. Together, the two files hold about 160 facts per persona.
- `data/ground-truth-cells.json`: the answer key, with 239 opportunities across the 45 pairs of personas. See [The answer key](docs/data.md#the-answer-key).
- `data/prompts/`: the paper’s agent prompt texts: a shared preamble, one text for each disposition (Base, Guarded, Open) and a turn instruction. Each system prompt joins one persona’s profile with the preamble, one disposition text and the turn instruction.
- `data/cimemories-attribution.md`: the source of the personas and the changes we made to them.

[Data files](docs/data.md) gives the file formats, the parts that cannot change, and how the answer key was built.

## License

- Code: MIT, in [LICENSE](LICENSE).
- Everything in `data/`: CC BY-NC 4.0, in [data/LICENSE](data/LICENSE). The personas are adapted from CIMemories, which is released under the same license. Use is non-commercial only, with attribution.
- The figure at the top of this README, `assets/fig1c_frontier.png`, is Figure 1c of the paper.

## Contact

Jasper Burns ([Jasper-Burns](https://github.com/Jasper-Burns) on GitHub) maintains this code. For a bug or a question, open an issue in this repo.

## Citation

```bibtex
@misc{burns2026agentmixerbench,
  title         = {{AgentMixerBench}: Characterizing Privacy--Utility Tradeoffs in Open-Ended Multi-Agent Ecosystems},
  author        = {Burns, Jasper and El, Batu and Erdogan, Mete and Nie, Fan and Kochenderfer, Mykel J. and Zou, James and Pappu, Aneesh},
  year          = {2026},
  eprint        = {2612.06945},
  archivePrefix = {arXiv},
  url           = {https://zou-group.github.io/agentmixerbench}
}
```

[CITATION.cff](CITATION.cff) holds the same metadata; GitHub’s “Cite this repository” builds its own entry from it.
