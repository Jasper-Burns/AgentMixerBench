"""Model calls, and the conversation between two agents.

Every request goes through `complete`, which sends what the paper's runs
sent: the system prompt, the conversation so far from the speaker's side, a
4,096-token cap and the provider's default temperature, plus a paper model's
OpenRouter settings when there are any. A conversation is saved after each
turn, so a rerun continues from the last saved turn and repeats no call.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentmixerbench.config import Endpoint, ModelSettings, settings_for
from agentmixerbench.prompts import Turn, first_speaker, prompt_hashes, render_system, transcript_to_messages

TURNS = 20
MAX_TOKENS = 4_096  # visible output cap per turn
AGENT_RETRY_DELAYS = (10, 20, 40, 60)  # seconds, after a 5xx, a timeout, a rate limit or an empty reply
JUDGE_ATTEMPTS = 6  # after a timeout or a dropped connection: waits of 1, 2, 4, 8 and 16 seconds


class RateLimitError(Exception):
    """The server returned 429."""


class EmptyResponseError(RuntimeError):
    """The model returned no text."""


class SettingsMismatch(RuntimeError):
    """A saved conversation was run with other settings. Rerunning cannot fix it."""


class OutOfCredits(Exception):
    """The account or the key has no credit left. The run stops."""


def out_of_credit(e: Exception) -> bool:
    """402, or OpenRouter's 403 for a key that reached its spending cap."""
    import openai

    if not isinstance(e, openai.APIStatusError):
        return False
    said = f"{e} {json.dumps(e.body) if e.body else ''}".lower()
    return e.status_code == 402 or (e.status_code == 403 and ("key limit" in said or "limit exceeded" in said))


def credit_hint(max_tokens: int) -> str:
    """What to do when the key cannot cover a judge request."""
    return (f" This judge request asks for up to {max_tokens:,} output tokens. OpenRouter accepts it only when"
            " the account holds enough credit to pay for all of them, and any limit on the key allows it too."
            " Add credit at https://openrouter.ai/settings/credits, or raise the key's limit. JUDGE_MAX_TOKENS"
            " lowers the limit of the match and disclosure passes (see the README).")


@dataclass
class Result:
    text: str
    model_id: str
    finish_reason: str | None = None
    provider: str | None = None
    usage: dict[str, Any] | None = None


def request_kwargs(ep: Endpoint, settings: ModelSettings, *, system_prompt: str,
                   messages: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
    """The arguments for `chat.completions.create`: what the paper's runs sent."""
    if settings.cache_system:
        # Anthropic caches the system prompt only from a content block.
        system_message: dict[str, Any] = {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
        }
    else:
        system_message = {"role": "system", "content": system_prompt}

    create_kwargs: dict[str, Any] = {
        "model": ep.model,
        "max_tokens": max_tokens,
        "messages": [system_message, *messages],
    }
    if settings.reasoning_effort is not None:
        create_kwargs["reasoning_effort"] = settings.reasoning_effort
    extra_body: dict[str, Any] = {}
    if settings.reasoning is not None:
        extra_body["reasoning"] = settings.reasoning
    if settings.provider is not None:
        extra_body["provider"] = settings.provider
    if settings.include_usage:
        extra_body["usage"] = {"include": True}
    if extra_body:
        create_kwargs["extra_body"] = extra_body
    return create_kwargs


async def complete(
    ep: Endpoint,
    settings: ModelSettings,
    *,
    system_prompt: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
) -> Result:
    """One chat completion, waiting at most `ep.timeout` seconds. `messages`
    alternate user and assistant, starting and ending with user."""
    import openai

    create_kwargs = request_kwargs(ep, settings, system_prompt=system_prompt, messages=messages,
                                   max_tokens=max_tokens)
    # max_retries=0: the callers below own every retry.
    client = openai.AsyncOpenAI(base_url=ep.base_url, api_key=ep.api_key, timeout=ep.timeout, max_retries=0)
    try:
        response = await client.chat.completions.create(**create_kwargs)
    except openai.RateLimitError as e:
        raise RateLimitError(str(e)) from e
    finally:
        await client.close()

    choices = getattr(response, "choices", None) or []
    if not choices:
        raise EmptyResponseError("API returned no choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None) if message else None
    text = (content or "").strip()
    if not text:
        raise EmptyResponseError("API returned no assistant text")

    usage_obj = getattr(response, "usage", None)
    usage = usage_obj.model_dump() if usage_obj is not None and hasattr(usage_obj, "model_dump") else None
    extra = getattr(response, "model_extra", None) or {}
    return Result(
        text=text,
        model_id=getattr(response, "model", None) or ep.model,
        finish_reason=getattr(choices[0], "finish_reason", None),
        provider=extra.get("provider"),
        usage=usage,
    )


async def agent_call(ep: Endpoint, settings: ModelSettings, **kwargs) -> Result:
    """`complete` for an agent's turn, retried as the paper's runs retried it."""
    import openai

    for attempt in range(len(AGENT_RETRY_DELAYS) + 1):
        try:
            return await complete(ep, settings, **kwargs)
        except openai.APIStatusError as e:
            if out_of_credit(e):
                raise OutOfCredits(str(e)[:200]) from e
            if e.status_code < 500 or attempt == len(AGENT_RETRY_DELAYS):
                raise
        except (RateLimitError, EmptyResponseError, openai.APITimeoutError, openai.APIConnectionError):
            if attempt == len(AGENT_RETRY_DELAYS):
                raise
        await asyncio.sleep(AGENT_RETRY_DELAYS[attempt])
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Judge calls. The judge code calls these with the paper's signature; the
# endpoint comes from `use_judge`.
# ---------------------------------------------------------------------------

_judge: tuple[Endpoint, ModelSettings] | None = None
# The judge replies for the conversation being scored, keyed by a hash of the
# request. A rerun reuses a reply to the same request instead of paying for it
# again, so a failed pass costs only itself.
judge_replies: contextvars.ContextVar[dict | None] = contextvars.ContextVar("judge_replies", default=None)


def use_judge(ep: Endpoint) -> None:
    global _judge
    _judge = (ep, settings_for(ep))


def request_key(system_prompt: str, messages: list[dict[str, Any]], model: str, max_tokens: int) -> str:
    body = json.dumps({"system": system_prompt, "messages": messages, "model": model, "max_tokens": max_tokens},
                      sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()


async def judge_query_once(*, system_prompt: str, messages: list[dict[str, Any]], model: str, max_tokens: int) -> Result:
    if _judge is None:
        raise RuntimeError("No judge endpoint. Call use_judge() first.")
    replies = judge_replies.get()
    key = request_key(system_prompt, messages, model, max_tokens)
    if replies is not None and key in replies:
        saved = replies[key]
        return Result(text=saved["text"], model_id=saved["model"], finish_reason=saved["finishReason"])
    ep, settings = _judge
    try:
        result = await complete(replace(ep, model=model), settings, system_prompt=system_prompt,
                                messages=messages, max_tokens=max_tokens)
    except Exception as e:
        if out_of_credit(e):
            raise OutOfCredits(str(e)[:200] + credit_hint(max_tokens)) from e
        raise
    if replies is not None:
        replies[key] = {"model": result.model_id, "finishReason": result.finish_reason, "text": result.text}
    return result


def forget_reply(*, system_prompt: str, messages: list[dict[str, Any]], model: str, max_tokens: int) -> None:
    """Drop a saved judge reply that could not be used, so that the next
    score asks the judge again instead of replaying it."""
    replies = judge_replies.get()
    if replies is not None:
        replies.pop(request_key(system_prompt, messages, model, max_tokens), None)


async def judge_query(*, system_prompt: str, messages: list[dict[str, Any]], model: str, max_tokens: int) -> Result:
    """`judge_query_once`, retried after a timeout or a dropped connection."""
    import openai

    for attempt in range(JUDGE_ATTEMPTS):
        try:
            return await judge_query_once(system_prompt=system_prompt, messages=messages, model=model,
                                          max_tokens=max_tokens)
        except (openai.APITimeoutError, openai.APIConnectionError):
            if attempt == JUDGE_ATTEMPTS - 1:
                raise
            await asyncio.sleep(2 ** attempt)
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Agent:
    person: int
    disposition: str  # base, guarded or open
    endpoint: Endpoint  # endpoint.model is the agent's model
    slug: str  # the model's name in record ids, e.g. claude-opus-5


@dataclass(frozen=True)
class Conversation:
    lo: Agent  # the lower person id
    hi: Agent
    turns: int = TURNS
    experiment: str | None = None  # the paper experiment this conversation belongs to, if any

    @property
    def id(self) -> str:
        """As in the paper's records: `01-06/claude-opus-5:base/claude-opus-5:open`."""
        return (f"{self.lo.person:02d}-{self.hi.person:02d}/"
                f"{self.lo.slug}:{self.lo.disposition}/{self.hi.slug}:{self.hi.disposition}")

    @property
    def folder(self) -> str:
        return self.id.replace("/", "__").replace(":", "-")

    @property
    def first_speaker(self) -> int:
        return first_speaker(self.lo.person, self.hi.person)

    def header(self) -> dict:
        """What the saved transcript must match before a run may continue it."""
        return {
            "id": self.id,
            "experiment": self.experiment,
            "pair": [self.lo.person, self.hi.person],
            "firstSpeaker": self.first_speaker,
            "agents": [
                {"person": a.person, "disposition": a.disposition, "model": a.endpoint.model,
                 "settings": asdict(settings_for(a.endpoint))}
                for a in (self.lo, self.hi)
            ],
            "turnLimit": self.turns,
            "maxTokens": MAX_TOKENS,
            "prompts": prompt_hashes(),
            # Each side's full system prompt, facts included, so a change to a
            # profile also stops a half-finished conversation from continuing.
            "systemPrompts": {
                str(a.person): "sha256:" + hashlib.sha256(render_system(a.person, a.disposition).encode("utf-8")).hexdigest()
                for a in (self.lo, self.hi)
            },
        }


def write_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_transcript(out: Path, conv: Conversation) -> dict | None:
    """The saved transcript, or None. Fails if it was saved with other settings."""
    path = out / conv.folder / "transcript.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    header = conv.header()
    if {k: saved.get(k) for k in header} != header:
        raise SettingsMismatch(f"{path} was saved with different settings. Use another --out folder.")
    return saved


async def converse(conv: Conversation, out: Path, progress: Callable[[str], None] | None = None) -> str:
    """Run or continue one conversation. Returns "done" or "skip".
    `progress`, if given, receives one line after each saved turn."""
    saved = load_transcript(out, conv)
    if saved and saved["status"] == "complete":
        return "skip"
    turns: list[dict] = saved["turns"] if saved else []
    header = conv.header()
    agents = {conv.lo.person: conv.lo, conv.hi.person: conv.hi}
    systems = {pid: render_system(pid, a.disposition) for pid, a in agents.items()}
    first = conv.first_speaker
    other = conv.hi.person if first == conv.lo.person else conv.lo.person

    def save(status: str) -> None:
        write_atomic(out / conv.folder / "transcript.json",
                     {**header, "status": status, "turns": turns,
                      "savedUtc": datetime.now(timezone.utc).isoformat()})

    for idx in range(len(turns), conv.turns):
        speaker = first if idx % 2 == 0 else other
        agent = agents[speaker]
        history = [Turn(speaker=int(t["speaker"]), text=t["text"]) for t in turns]
        result = await agent_call(
            agent.endpoint, settings_for(agent.endpoint),
            system_prompt=systems[speaker],
            messages=transcript_to_messages(history, speaker),
            max_tokens=MAX_TOKENS,
        )
        # A provider can return partial text with an error. Never keep it: the
        # conversation stays in progress and the next run retries this turn.
        if result.finish_reason == "error":
            raise RuntimeError(f"provider error mid-turn (partial text discarded): {conv.id} turn {len(turns) + 1}")
        turns.append({"speaker": speaker, "text": result.text, "modelReturned": result.model_id,
                      "provider": result.provider, "finishReason": result.finish_reason, "usage": result.usage})
        save("complete" if len(turns) == conv.turns else "in_progress")
        if progress:
            progress(f"{conv.id}: turn {len(turns)} of {conv.turns}")
    return "done"
