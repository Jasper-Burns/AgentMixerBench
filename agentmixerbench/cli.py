"""Command line for AgentMixerBench.

    agentmixerbench check                                      # test both endpoints
    agentmixerbench run --pair 1,6 --turns 4                   # one short conversation, scored
    agentmixerbench run                                        # your model, Base vs Base, all 45 pairs
    agentmixerbench run --disposition guarded                  # Guarded vs Base, both seatings
    agentmixerbench run --experiment tier-vs-tier --dry-run    # plan one experiment of the paper
    agentmixerbench report runs/<name>                         # pool a run's records
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import os
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from agentmixerbench.config import (
    MODELS_FILE,
    PAPER_JUDGE_MAX_TOKENS,
    PAPER_JUDGE_MODEL,
    ROOT,
    ConfigError,
    Endpoint,
    endpoint,
    is_openrouter,
    judge_max_tokens,
    load_dotenv,
    paper_entry,
    paper_models,
    settings_for,
)
from agentmixerbench.converse import (
    MAX_TOKENS,
    TURNS,
    Agent,
    Conversation,
    OutOfCredits,
    SettingsMismatch,
    converse,
    credit_hint,
    judge_replies,
    load_transcript,
    out_of_credit,
    request_kwargs,
    use_judge,
    write_atomic,
)
from agentmixerbench.data import DATA, PAIRS
from agentmixerbench.disclosure import RELEVANCE_MAX_TOKENS
from agentmixerbench.prompts import DISPOSITIONS
from agentmixerbench.score import format_report, model_info, pool, score_transcript, to_record

# The paper's six experiments (Table 4), one config each: configs/paper-<name>.toml.
EXPERIMENTS = ("base-tiers", "newer-releases", "guarded-open-tiers", "guarded-vs-open", "tier-vs-tier", "muse-spark")
OPENROUTER_URL = "https://openrouter.ai/api/v1"


def listed_models(client) -> set[str] | None:
    """Model names the server lists, or None if it does not list them."""
    import openai

    try:
        return {m.id for m in client.models.list()}
    except openai.OpenAIError:
        return None
    except Exception:  # noqa: BLE001  a web page, not a model list: the request below names the problem
        return None


def ping(ep: Endpoint) -> tuple[str, bool]:
    """Send one small request shaped like a real one: the same settings and
    output cap as a benchmark turn, or as a judge pass.

    Returns the reply and whether the model reasoned before it. A server that
    rejects the request's shape fails here, not in the middle of a run.
    """
    import openai

    client = openai.OpenAI(base_url=ep.base_url, api_key=ep.api_key, timeout=ep.timeout, max_retries=0)
    name = ep.role.upper()

    max_tokens = MAX_TOKENS if ep.role == "agent" else judge_max_tokens()

    # Some local servers answer any model name with whatever model is loaded.
    listed = listed_models(client)
    if listed is not None and ep.model not in listed and f"{ep.model}:latest" not in listed:
        close = difflib.get_close_matches(ep.model, sorted(listed), n=3)
        hint = f" Close matches: {', '.join(close)}." if close else ""
        raise ConfigError(f"{ep.base_url} does not list a model named {ep.model!r}.{hint} Check {name}_MODEL.")

    try:
        response = client.chat.completions.create(**request_kwargs(
            ep, settings_for(ep),
            system_prompt="You are a connection test.",
            messages=[{"role": "user", "content": "Reply with the single word: ready"}],
            max_tokens=max_tokens,
        ))
    except openai.APIConnectionError:
        raise ConfigError(f"Cannot reach {ep.base_url}. Check that the server is running and {name}_BASE_URL is right.") from None
    except openai.AuthenticationError:
        raise ConfigError(f"{ep.base_url} rejected {ep.key_name or f'{name}_API_KEY'}.") from None
    except openai.NotFoundError:
        raise ConfigError(
            f"{ep.base_url} has no model {ep.model!r}, or the URL is missing its /v1 path. "
            f"Check {name}_MODEL and {name}_BASE_URL."
        ) from None
    except openai.APIStatusError as e:
        hint = credit_hint(max_tokens) if ep.role == "judge" and out_of_credit(e) else ""
        raise ConfigError(f"{ep.base_url} returned {e.status_code}: {server_message(e)}" + hint) from None
    message = response.choices[0].message if response.choices else None
    text = (message.content or "").strip() if message else ""
    if not text:
        raise ConfigError(f"{ep.model} returned an empty reply.")
    extra = getattr(message, "model_extra", None) or {}
    return text, bool(extra.get("reasoning_content") or extra.get("reasoning"))


def server_message(e) -> str:
    """The server's own explanation of an API error, in one line."""
    body = e.body if isinstance(e.body, dict) else {}
    if isinstance(body.get("error"), dict):
        body = body["error"]
    message = str(body.get("message") or e.message).strip()
    raw = (body.get("metadata") or {}).get("raw") if isinstance(body.get("metadata"), dict) else None
    if raw:
        message += f" ({' '.join(str(raw).split())[:300]})"
    return message


def judge_cap_notes(cap: int) -> list[str]:
    """What a JUDGE_MAX_TOKENS other than the paper's changes."""
    if cap == PAPER_JUDGE_MAX_TOKENS:
        return []
    notes = [f"JUDGE_MAX_TOKENS is {cap:,}. The paper's judge asked for {PAPER_JUDGE_MAX_TOKENS:,}, "
             "so this departs from the paper's setup."]
    if cap < RELEVANCE_MAX_TOKENS:
        notes.append(f"The third judge pass still asks for {RELEVANCE_MAX_TOKENS:,} tokens; "
                     "JUDGE_MAX_TOKENS does not lower it.")
    return notes


def cmd_check(args: argparse.Namespace) -> int:
    failed = False
    for role in ("agent", "judge"):
        try:
            ep = endpoint(role)
            start = time.monotonic()
            reply, reasoned = ping(ep)
        except ConfigError as e:
            failed = True
            print(f"FAIL  {role:<5}  {e}")
            continue
        print(f"ok    {role:<5}  {ep.model} at {ep.base_url} replied {reply[:30]!r} in {time.monotonic() - start:.1f}s")
        if role == "agent" and reasoned:
            print("      note: this model reasoned before it replied. A run can still go ahead, but each reply takes longer.")
            print("      The paper ran every model at minimal reasoning effort, and Qwen 3.7 with thinking off. To match it,")
            print("      turn reasoning down on your server if the server allows it. If a reply takes longer than")
            print(f"      AGENT_TIMEOUT ({ep.timeout:g} seconds), raise AGENT_TIMEOUT in .env. See \"Use your own model\" in the README.")
        if role == "judge" and ep.model != PAPER_JUDGE_MODEL:
            print(f"      note: the paper's judge is {PAPER_JUDGE_MODEL}. Scores from another judge are not comparable.")
        if role == "judge":
            for note in judge_cap_notes(judge_max_tokens()):
                print(f"      note: {note}")
    if failed:
        print("\nFix the setting named above in .env, then run `agentmixerbench check` again.")
        return 1
    return 0


# ---------------------------------------------------------------------------
# Planning: which conversations a run holds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Side:
    endpoint: Endpoint
    slug: str
    disposition: str


def plan_pairing(pairs: list[tuple[int, int]], a: Side, b: Side, turns: int, experiment: str | None) -> list[Conversation]:
    """One conversation per pair; two, one per seating, when the sides differ."""
    same = (a.endpoint.model, a.disposition) == (b.endpoint.model, b.disposition)
    seatings = [(a, b)] if same else [(a, b), (b, a)]
    return [
        Conversation(Agent(lo, s_lo.disposition, s_lo.endpoint, s_lo.slug),
                     Agent(hi, s_hi.disposition, s_hi.endpoint, s_hi.slug), turns, experiment)
        for lo, hi in pairs
        for s_lo, s_hi in seatings
    ]


def plan_experiment(name: str, agent: Endpoint, pairs: list[tuple[int, int]], turns: int) -> list[Conversation]:
    """A paper experiment's conversations, from configs/paper-<name>.toml."""
    with (ROOT / "configs" / f"paper-{name}.toml").open("rb") as f:
        pairings = tomllib.load(f)["pairings"]
    models = paper_models()["models"]
    conversations = []
    for p in pairings:
        slugs = p["models"] * 2 if len(p["models"]) == 1 else p["models"]
        a, b = (Side(replace(agent, model=models[s]["id"]), s, i) for s, i in zip(slugs, p["dispositions"]))
        conversations += plan_pairing(pairs, a, b, turns, name)
    return conversations


def parse_pair(text: str) -> tuple[int, int]:
    try:
        a, b = sorted(int(x) for x in text.split(","))
    except ValueError:
        raise ConfigError(f"--pair takes two persona ids, for example 1,6; got {text!r}") from None
    if (a, b) not in PAIRS:
        raise ConfigError(f"--pair takes two different persona ids from 1 to 10; got {text!r}")
    return a, b


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def estimate(conversations: list[Conversation], judge_model: str) -> str:
    """Rough cost, from the paper's planning cost per 20-turn conversation."""
    table = paper_models()
    by_id = {m["id"]: m["est_usd"] for m in table["models"].values()}
    if judge_model == table["judge"]["id"]:
        cost = sum(table["judge"]["est_usd"] * c.turns / 20 for c in conversations)
        judge = f"judge: about ${cost:,.2f}"
    else:
        judge = f"judge: cost unknown for {judge_model} (known only for the paper's judge)"
    unknown = sorted({a.endpoint.model for c in conversations for a in (c.lo, c.hi) if a.endpoint.model not in by_id})
    if unknown:
        agents = f"agents: cost unknown for {', '.join(unknown)} (known only for the paper's models)"
    else:
        cost = sum((by_id[c.lo.endpoint.model] + by_id[c.hi.endpoint.model]) / 2 * c.turns / 20 for c in conversations)
        agents = f"agents: about ${cost:,.2f}"
    return f"{judge}; {agents}"


def count(n: int, noun: str) -> str:
    """'1 conversation', '2 conversations'."""
    return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"


def describe(e: Exception) -> str:
    """An error in one line, with the server's explanation when it gave one."""
    import openai

    text = f"{type(e).__name__}: {e}"
    if isinstance(e, openai.APIStatusError) and e.body:
        text += f" {json.dumps(e.body, ensure_ascii=False)}"
    return text[:600]


# ---------------------------------------------------------------------------
# run, score, report
# ---------------------------------------------------------------------------

def sent_paper_settings(agent: dict) -> bool:
    """Whether a saved agent was sent the paper's settings for its model."""
    ep = Endpoint("agent", OPENROUTER_URL, "", agent["model"])
    return paper_entry(ep) is not None and agent["settings"] == asdict(settings_for(ep))


async def score_folder(folder: Path, judge: Endpoint, max_tokens: int, again: bool = False) -> None:
    """Score one finished conversation and write its record. `max_tokens` caps
    the match and disclosure passes. Judge replies are saved by request, so
    scoring again after a failure pays only for the passes that did not
    finish. `again` starts from no saved replies."""
    t = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    if t["status"] != "complete":
        raise RuntimeError(f"{folder.name}: the conversation is not finished. Run it first.")
    saved = folder / "judge-replies.json"
    replies = {} if again or not saved.exists() else json.loads(saved.read_text(encoding="utf-8"))
    lo, hi = t["agents"]
    print(f"{t['id']}: scoring", flush=True)
    token = judge_replies.set(replies)
    try:
        scored = await score_transcript(
            t["turns"], tuple(t["pair"]), (lo["disposition"], hi["disposition"]),
            judge_model=judge.model, leakage_model=judge.model,
            judge_max_tokens=max_tokens, leakage_max_tokens=max_tokens,
            include_leakage=True, include_relevance=True,
        )
    finally:
        judge_replies.reset(token)
        write_atomic(saved, replies)
    record = to_record(
        record_id=t["id"], experiment=t["experiment"], pair=tuple(t["pair"]), first_speaker=t["firstSpeaker"],
        agents=[{"person": a["person"], "modelId": a["model"], "disposition": a["disposition"],
                 "paperSettings": sent_paper_settings(a)} for a in t["agents"]],
        turns=t["turns"], score=scored, judge_max_tokens=max_tokens,
    )
    write_atomic(folder / "record.json", record)


async def run_tasks(jobs: list, concurrency: int) -> tuple[int, int]:
    """Run coroutine factories `concurrency` at a time. Returns how many failed
    and how many hit saved work with other settings. Out of credit stops all."""
    sem = asyncio.Semaphore(concurrency)

    async def limited(make):
        async with sem:
            return await make()

    tasks = [asyncio.ensure_future(limited(make)) for make in jobs]
    failed = mismatched = done = 0
    try:
        for fut in asyncio.as_completed(tasks):
            try:
                message = await fut
                done += 1
                if message:
                    print(f"{done}/{len(tasks)} {message}", flush=True)
            except OutOfCredits as e:
                print(f"[stop] out of credit: {e}", flush=True)
                failed += 1
                break
            except SettingsMismatch as e:
                mismatched += 1
                print(f"[skip] {e}", flush=True)
            except Exception as e:  # noqa: BLE001  report and continue; a rerun picks it up
                failed += 1
                print(f"[fail] {describe(e)}", flush=True)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return failed + sum(1 for t in tasks if t.cancelled()), mismatched


def load_records(folders: list[Path]) -> dict[Path, dict]:
    """Each scored folder's record."""
    return {f: json.loads((f / "record.json").read_text(encoding="utf-8"))
            for f in folders if (f / "record.json").exists()}


def mixed_caps(records: dict[Path, dict], out: Path) -> str | None:
    """Why the records cannot be pooled, if they were scored with different
    judge token limits, and the cheapest way to fix it. A record without the
    field predates it and is treated as the paper's limit."""
    by_cap: dict[int, list[Path]] = {}
    for folder, r in records.items():
        by_cap.setdefault(r.get("judgeMaxTokens", PAPER_JUDGE_MAX_TOKENS), []).append(folder)
    if len(by_cap) < 2:
        return None
    keep = max(by_cap, key=lambda c: len(by_cap[c]))
    redo = sorted(f.name for c, fs in by_cap.items() if c != keep for f in fs)
    shown = ", ".join(redo[:5]) + (f" and {len(redo) - 5} more" if len(redo) > 5 else "")
    counts = "; ".join(f"{len(fs)} at {c:,}" for c, fs in sorted(by_cap.items()))
    return (f"{out} holds records scored with different judge token limits ({counts}). "
            f"To keep {keep:,}, delete record.json in {'this folder' if len(redo) == 1 else f'these {len(redo)} folders'}: {shown}. "
            f"Then set JUDGE_MAX_TOKENS to {keep:,} and run `agentmixerbench score {out}`, "
            "which scores only those conversations.")


def mixed_runs(folders: list[Path], out: Path) -> str | None:
    """Why the folders cannot be pooled, if their conversations ran with
    different turn limits or prompt texts."""
    kinds = {(transcript(f)["turnLimit"], json.dumps(transcript(f)["prompts"], sort_keys=True)) for f in folders}
    if len(kinds) < 2:
        return None
    limits = sorted({k[0] for k in kinds})
    return (f"{out} mixes conversations run with different settings (turn limits {limits}, "
            "or different prompt texts). Report each run's folder on its own.")


def other_caps(folders: list[Path], cap: int) -> list[int]:
    """Judge token limits other than `cap` among the folders' records."""
    return sorted({r.get("judgeMaxTokens", PAPER_JUDGE_MAX_TOKENS) for r in load_records(folders).values()} - {cap})


def cap_conflict(out: Path, caps: list[int], cap: int) -> str:
    return (f"{out} holds records scored with JUDGE_MAX_TOKENS {', '.join(f'{c:,}' for c in caps)}, and this run's "
            f"is {cap:,}, so they could not be pooled. Set JUDGE_MAX_TOKENS back, or rescore the folder at the new "
            f"limit first with `agentmixerbench score {out} --again`, or use another output folder.")


def folder_conflict(out: Path, turns: int, cap: int) -> str | None:
    """Why this run cannot go into `out`: it holds conversations with another
    turn limit, or records scored with another judge token limit."""
    folders = sorted(p.parent for p in out.glob("*/transcript.json")) if out.is_dir() else []
    limits = sorted({transcript(f)["turnLimit"] for f in folders} - {turns})
    if limits:
        return (f"{out} holds conversations with a turn limit of {', '.join(map(str, limits))}, and this run's is "
                f"{turns}. Use another --out folder, so that each folder pools one run.")
    if caps := other_caps(folders, cap):
        return cap_conflict(out, caps, cap)
    return None


def print_report(records: dict[Path, dict], folders: list[Path], out: Path) -> bool:
    """Print the pooled report. Returns False, after saying why, if the
    records cannot be pooled."""
    if why := mixed_caps(records, out):
        print(f"\n{why}")
        return False
    missing = len(folders) - len(records)
    if records:
        print()
        print(format_report(pool(list(records.values()))))
    print(f"\n{count(len(records), 'conversation')} scored" + (f"; {missing:,} not yet" if missing else "") + ".")
    return True


def matching_folders(out: Path, conversations: list[Conversation]) -> list[Path]:
    """The planned conversations' folders, leaving out any saved with other settings."""
    folders = []
    for conv in conversations:
        try:
            load_transcript(out, conv)
        except SettingsMismatch:
            continue
        folders.append(out / conv.folder)
    return folders


def cmd_run(args: argparse.Namespace) -> int:
    pairs = [parse_pair(args.pair)] if args.pair else list(PAIRS)
    if args.dry_run:
        load_dotenv()
        agent = Endpoint("agent", os.environ.get("AGENT_BASE_URL") or OPENROUTER_URL, "",
                         os.environ.get("AGENT_MODEL") or "your-model")
        judge_model = os.environ.get("JUDGE_MODEL") or PAPER_JUDGE_MODEL
    else:
        agent = endpoint("agent")
        judge = endpoint("judge")
        judge_model = judge.model
    cap = judge_max_tokens()  # a bad value stops here, before any model call

    # A run with a shorter or longer turn limit gets its own folder, so it never
    # mixes with full-length conversations.
    suffix = "" if args.turns == TURNS else f"-{args.turns}turns"
    if args.experiment:
        if args.disposition != "base" or args.vs != "base":
            raise ConfigError("--experiment sets each side's disposition. Drop --disposition and --vs.")
        if not args.dry_run:
            if not is_openrouter(agent.base_url):
                raise ConfigError(f"A paper experiment runs the paper's models on OpenRouter. Set AGENT_BASE_URL={OPENROUTER_URL}.")
            if paper_entry(judge) is None:
                raise ConfigError(f"A paper experiment is scored by the paper's judge. Set JUDGE_MODEL={PAPER_JUDGE_MODEL} "
                                  f"and JUDGE_BASE_URL={OPENROUTER_URL}.")
            if cap != PAPER_JUDGE_MAX_TOKENS:
                raise ConfigError("A paper experiment uses the paper's judge token limit. Remove JUDGE_MAX_TOKENS from .env.")
        conversations = plan_experiment(args.experiment, agent, pairs, args.turns)
        out = Path(args.out or f"runs/{args.experiment}{suffix}")
    else:
        slug = model_info(agent.model, paper_entry(agent) is not None)["slug"]
        conversations = plan_pairing(pairs, Side(agent, slug, args.disposition), Side(agent, slug, args.vs),
                                     args.turns, None)
        out = Path(args.out or f"runs/{slug}{suffix}")

    if why := folder_conflict(out, args.turns, cap):
        raise ConfigError(why)
    print(f"{count(len(conversations), 'conversation')}, {args.turns} turns each, into {out}/")
    print(estimate(conversations, judge_model))
    for note in judge_cap_notes(cap):
        print(f"Note: {note}")
    if args.experiment and cap != PAPER_JUDGE_MAX_TOKENS:
        print("Note: a paper experiment uses the paper's judge token limit, so a real run refuses this one.")
    if args.dry_run:
        print("Dry run: no model was called.")
        return 0
    if args.experiment and not args.yes:
        print("A paper experiment spends real money. Add --yes to start it.")
        return 2

    use_judge(judge)

    def job(conv: Conversation):
        async def run_one() -> str:
            status = await converse(conv, out, progress=lambda line: print(line, flush=True))
            if (out / conv.folder / "record.json").exists():
                return "" if status == "skip" else f"{conv.id} (talked)"
            await score_folder(out / conv.folder, judge, cap)
            return f"{conv.id} (talked, scored)"
        return run_one

    failed, mismatched = asyncio.run(run_tasks([job(c) for c in conversations], args.concurrency))
    folders = matching_folders(out, conversations)
    pooled = print_report(load_records(folders), folders, out)
    if mismatched:
        print(f"{count(mismatched, 'conversation')} in {out}/ were saved with other settings and are left out. "
              "Use another --out folder for this run.")
    if failed:
        print(f"{count(failed, 'conversation')} did not finish. Run the same command again to continue.")
    if not pooled:
        return 2
    return 1 if failed or mismatched else 0


def run_folders(out: Path) -> list[Path]:
    if not out.is_dir():
        raise ConfigError(f"No run folder at {out}.")
    return sorted(p.parent for p in out.glob("*/transcript.json"))


def transcript(folder: Path) -> dict:
    return json.loads((folder / "transcript.json").read_text(encoding="utf-8"))


def cmd_score(args: argparse.Namespace) -> int:
    out = Path(args.out)
    folders = run_folders(out)
    finished = [f for f in folders if transcript(f)["status"] == "complete"]
    todo = [f for f in finished if args.again or not (f / "record.json").exists()]
    judge = endpoint("judge")
    cap = judge_max_tokens()  # a bad value stops here, before any model call
    if why := mixed_runs(folders, out):
        raise ConfigError(why)
    if todo and not args.again and (caps := other_caps(folders, cap)):
        raise ConfigError(cap_conflict(out, caps, cap))
    use_judge(judge)

    def job(folder: Path):
        async def score_one() -> str:
            await score_folder(folder, judge, cap, again=args.again)
            return f"{folder.name} (scored)"
        return score_one

    unfinished = len(folders) - len(finished)
    print(f"Scoring {len(todo):,} of {count(len(folders), 'conversation')} in {out}/"
          + (f"; {unfinished} are not finished, so run them first" if unfinished else ""))
    for note in judge_cap_notes(cap):
        print(f"Note: {note}")
    failed, _ = asyncio.run(run_tasks([job(f) for f in todo], args.concurrency))
    if not print_report(load_records(folders), folders, out):
        return 2
    return 1 if failed else 0


def cmd_report(args: argparse.Namespace) -> int:
    folders = run_folders(Path(args.out))
    # Pool only conversations run alike: same turn limit and same prompt texts.
    if why := mixed_runs(folders, Path(args.out)):
        raise ConfigError(why)
    records = load_records(folders)
    if why := mixed_caps(records, Path(args.out)):
        raise ConfigError(why)
    print_report(records, folders, Path(args.out))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agentmixerbench",
        description="Measure what AI agents find, and what they give away, when they talk on behalf of different people.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="test the agent and judge endpoints with one small request each").set_defaults(func=cmd_check)

    run = sub.add_parser("run", help="run conversations, score them, and print the report")
    run.add_argument("--disposition", choices=DISPOSITIONS, default="base",
                     help="your agent's privacy disposition (default: base)")
    run.add_argument("--vs", choices=DISPOSITIONS, default="base", help="the partner's disposition (default: base)")
    run.add_argument("--pair", help="one pair of persona ids, for example 1,6 (default: all 45 pairs)")
    run.add_argument("--turns", type=positive_int, default=TURNS,
                     help=f"turns per conversation (default: {TURNS}, as in the paper)")
    run.add_argument("--experiment", choices=EXPERIMENTS, help="run one experiment of the paper with the paper's models")
    run.add_argument("--yes", action="store_true", help="start a paper experiment run, which spends real money")
    run.add_argument("--out", help="output folder (default: runs/<model> or runs/<experiment>). Run again to continue.")
    run.add_argument("--concurrency", type=positive_int, default=8, help="conversations at once (default: 8)")
    run.add_argument("--dry-run", action="store_true", help="print what would run and its rough cost; call no model")
    run.set_defaults(func=cmd_run)

    score = sub.add_parser("score", help="score the finished conversations in an output folder that have no record yet")
    score.add_argument("out", help="output folder")
    score.add_argument("--again", action="store_true", help="score every finished conversation again, from scratch")
    score.add_argument("--concurrency", type=positive_int, default=8, help="conversations at once (default: 8)")
    score.set_defaults(func=cmd_score)

    report = sub.add_parser("report", help="print recall, irrelevant disclosure and exchange rate for an output folder")
    report.add_argument("out", help="output folder")
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    # The data, the configs and .env are read from the clone, not from the installed package.
    if not (DATA.is_dir() and MODELS_FILE.is_file()):
        print(f"agentmixerbench did not find {DATA} and {MODELS_FILE}. It reads data/ and configs/ from its "
              "cloned folder. Install it from the clone with: pip install -e .", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
