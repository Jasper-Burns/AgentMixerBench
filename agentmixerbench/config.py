"""Endpoint settings, read from `.env` at the repo root.

There are two endpoints. The agent is the model under test. The judge is the
model that scores conversations. Both speak the OpenAI Chat Completions API.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
MODELS_FILE = ROOT / "configs" / "models.toml"
PLACEHOLDER = "your-key-here"
PAPER_JUDGE_MODEL = "anthropic/claude-sonnet-5.5"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


class ConfigError(RuntimeError):
    """A setting is missing, still holds its placeholder, or does not work."""


DEFAULT_TIMEOUT = 180.0  # seconds per request, as in the paper's runs
PAPER_JUDGE_MAX_TOKENS = 128_000  # output cap per match and disclosure pass, as in the paper's runs


@dataclass(frozen=True)
class Endpoint:
    role: str  # "agent" or "judge"
    base_url: str
    api_key: str
    model: str
    timeout: float = DEFAULT_TIMEOUT  # seconds per request
    key_name: str = ""  # the setting the key came from, for error messages


DOTENV = ROOT / ".env"  # the tests point this elsewhere, so a developer's .env never reaches them


def load_dotenv(path: Path | None = None) -> None:
    """Copy KEY=value lines from `.env` into os.environ. Variables already set win."""
    path = path or DOTENV
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _setting(name: str) -> str:
    return os.environ.get(name, "").strip()


def endpoint(role: str) -> Endpoint:
    """Read the AGENT_* or JUDGE_* settings and check that they are usable."""
    load_dotenv()
    prefix = role.upper()
    base_url = _setting(f"{prefix}_BASE_URL").rstrip("/")
    model = _setting(f"{prefix}_MODEL")
    key_name = f"{prefix}_API_KEY"
    api_key = _setting(key_name)

    # One key covers both endpoints when they share a server.
    if role == "judge" and not api_key and base_url == _setting("AGENT_BASE_URL").rstrip("/"):
        key_name = "AGENT_API_KEY"
        api_key = _setting(key_name)

    missing = [f"{prefix}_{name}" for name, value in (("BASE_URL", base_url), ("MODEL", model)) if not value]
    if missing:
        raise ConfigError(f"Set {' and '.join(missing)} in .env (copy .env.example to start).")
    if api_key == PLACEHOLDER:
        raise ConfigError(f"{key_name} in .env is still the placeholder. Paste your key.")
    if not api_key:
        if urlparse(base_url).hostname not in LOCAL_HOSTS:
            reuse = (" An empty JUDGE_API_KEY reuses AGENT_API_KEY only when JUDGE_BASE_URL equals AGENT_BASE_URL"
                     f" (now {_setting('AGENT_BASE_URL') or 'empty'}); check AGENT_BASE_URL if you meant OpenRouter."
                     if role == "judge" and base_url != _setting("AGENT_BASE_URL").rstrip("/") else "")
            raise ConfigError(f"{base_url} needs a key. Set {prefix}_API_KEY in .env.{reuse}")
        # Local servers ignore the key, but the client needs a string.
        api_key = "not-needed"

    # A local model that thinks before it answers can need longer than the
    # paper's 180 seconds per request.
    timeout_text = _setting(f"{prefix}_TIMEOUT")
    try:
        timeout = float(timeout_text) if timeout_text else DEFAULT_TIMEOUT
    except ValueError:
        raise ConfigError(f"{prefix}_TIMEOUT must be a number of seconds, got {timeout_text!r}.") from None
    if timeout <= 0:
        raise ConfigError(f"{prefix}_TIMEOUT must be more than 0 seconds, got {timeout_text!r}.")
    return Endpoint(role, base_url, api_key, model, timeout, key_name)


def judge_max_tokens() -> int:
    """JUDGE_MAX_TOKENS from .env, or the paper's 128,000.

    OpenRouter refuses a request that the key could not pay for at its full
    output cap. A lower cap lets a key with little credit through, but it
    departs from the paper's setup.
    """
    load_dotenv()
    text = _setting("JUDGE_MAX_TOKENS")
    if not text:
        return PAPER_JUDGE_MAX_TOKENS
    try:
        tokens = int(text)
    except ValueError:
        raise ConfigError(f"JUDGE_MAX_TOKENS must be a whole number of tokens, got {text!r}.") from None
    if tokens <= 0:
        raise ConfigError(f"JUDGE_MAX_TOKENS must be more than 0, got {text!r}.")
    return tokens


@dataclass(frozen=True)
class ModelSettings:
    """Extra request settings for one model. All empty for a model outside the
    paper, or on a server other than OpenRouter."""
    provider: dict | None = None
    reasoning: dict | None = None
    reasoning_effort: str | None = None
    cache_system: bool = False
    include_usage: bool = False


@lru_cache(maxsize=1)
def paper_models() -> dict:
    """`configs/models.toml`: the paper's models and judge, with their settings."""
    with MODELS_FILE.open("rb") as f:
        return tomllib.load(f)


def is_openrouter(base_url: str) -> bool:
    return urlparse(base_url).hostname == "openrouter.ai"


def paper_entry(ep: Endpoint) -> dict | None:
    """The paper's entry for `ep` when it names a paper model, or the paper's
    judge, on OpenRouter. On any other server the paper's settings cannot be
    sent, so there is no entry."""
    if not is_openrouter(ep.base_url):
        return None
    table = paper_models()
    entries = [table["judge"]] if ep.role == "judge" else list(table["models"].values())
    return next((m for m in entries if m["id"] == ep.model), None)


def settings_for(ep: Endpoint) -> ModelSettings:
    """The paper's settings for `ep` when it has a paper entry. Agents on
    OpenRouter also ask for token usage and cost."""
    include_usage = is_openrouter(ep.base_url) and ep.role == "agent"
    m = paper_entry(ep)
    if m is None:
        return ModelSettings(include_usage=include_usage)
    return ModelSettings(
        provider=m.get("provider"),
        reasoning=m.get("reasoning"),
        reasoning_effort=m.get("reasoning_effort"),
        cache_system=m.get("cache_system", False),
        include_usage=include_usage,
    )
