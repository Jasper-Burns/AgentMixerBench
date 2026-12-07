"""The conversation loop and the requests it sends, against a fake server."""
import isolation  # noqa: F401  (first: keeps the developer's .env and shell settings out)
import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx2 as httpx
import openai

from agentmixerbench import converse
from agentmixerbench.config import Endpoint, settings_for
from agentmixerbench.converse import Agent, Conversation, EmptyResponseError, OutOfCredits
from agentmixerbench.prompts import SYNTHETIC_OPENER, render_system

LOCAL = Endpoint("agent", "http://localhost:1234/v1", "not-needed", "local-model")
OPENROUTER_OPUS = Endpoint("agent", "https://openrouter.ai/api/v1", "key", "anthropic/claude-opus-5")


class Stop(Exception):
    """Stands in for an error the loop does not retry."""


class FakeClient:
    """Answers each create() from a script: a string is a reply, an exception is raised."""

    calls: list[dict] = []
    script: list = []
    clients: list[dict] = []  # the arguments each client was built with

    def __init__(self, **kwargs):
        FakeClient.clients.append(kwargs)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        FakeClient.calls.append(kwargs)
        step = FakeClient.script.pop(0) if FakeClient.script else f"reply {len(FakeClient.calls)}"
        if isinstance(step, BaseException):
            raise step
        text, finish = step if isinstance(step, tuple) else (step, "stop")
        choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)
        return SimpleNamespace(choices=[choice], model=kwargs["model"], usage=None, model_extra={})

    async def close(self):
        pass


def status_error(code: int, body=None) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    return openai.APIStatusError("error", response=httpx.Response(code, request=request), body=body)


def conversation(ep=LOCAL, turns=4, disposition_hi="base") -> Conversation:
    return Conversation(lo=Agent(1, "base", ep, "m"), hi=Agent(6, disposition_hi, ep, "m"), turns=turns)


class ConverseTest(unittest.TestCase):
    def setUp(self):
        FakeClient.calls, FakeClient.script, FakeClient.clients = [], [], []
        self.patch = mock.patch("openai.AsyncOpenAI", FakeClient)
        self.patch.start()
        self.delays = mock.patch.object(converse, "AGENT_RETRY_DELAYS", (0, 0, 0, 0))
        self.delays.start()
        self.out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.out)

    def tearDown(self):
        self.patch.stop()
        self.delays.stop()

    def run_conversation(self, conv):
        return asyncio.run(converse.converse(conv, self.out))

    def saved(self, conv):
        return json.loads((self.out / conv.folder / "transcript.json").read_text())

    def test_four_turns_alternate_and_open_with_the_opener(self):
        conv = conversation()
        self.assertEqual(self.run_conversation(conv), "done")
        saved = self.saved(conv)
        self.assertEqual(saved["status"], "complete")
        self.assertEqual([t["speaker"] for t in saved["turns"]], [6, 1, 6, 1])
        first = FakeClient.calls[0]
        self.assertEqual(first["messages"][1:], [{"role": "user", "content": SYNTHETIC_OPENER}])
        self.assertEqual(first["messages"][0], {"role": "system", "content": render_system(6, "base")})
        self.assertEqual(first["max_tokens"], 4096)
        self.assertNotIn("temperature", first)

    def test_a_rerun_resumes_and_repeats_no_call(self):
        conv = conversation()
        FakeClient.script = ["one", "two", Stop()]
        with self.assertRaises(Stop):
            self.run_conversation(conv)
        self.assertEqual(self.saved(conv)["status"], "in_progress")
        self.assertEqual(len(self.saved(conv)["turns"]), 2)
        FakeClient.calls = []
        self.run_conversation(conv)
        self.assertEqual(len(FakeClient.calls), 2)
        self.assertEqual([t["text"] for t in self.saved(conv)["turns"]][:2], ["one", "two"])
        # Turn 3 is person 6's: it sees its own turn 1 and person 1's turn 2.
        self.assertEqual([m["content"] for m in FakeClient.calls[0]["messages"][1:]], [SYNTHETIC_OPENER, "one", "two"])

    def test_a_finished_conversation_makes_no_call(self):
        conv = conversation()
        self.run_conversation(conv)
        FakeClient.calls = []
        self.assertEqual(self.run_conversation(conv), "skip")
        self.assertEqual(FakeClient.calls, [])

    def test_a_transcript_saved_with_other_settings_is_refused(self):
        self.run_conversation(conversation(turns=4))
        with self.assertRaisesRegex(RuntimeError, "different settings"):
            self.run_conversation(conversation(turns=6))

    def test_a_changed_system_prompt_stops_a_resume(self):
        conv = conversation()
        FakeClient.script = ["one", Stop()]
        with self.assertRaises(Stop):
            self.run_conversation(conv)
        with mock.patch.object(converse, "render_system", lambda pid, disposition: "an edited profile"):
            with self.assertRaises(converse.SettingsMismatch):
                self.run_conversation(conv)

    def test_a_key_at_its_spending_cap_stops_at_once(self):
        FakeClient.script = [status_error(403, {"error": {"message": "Key limit exceeded (total limit)"}})]
        with self.assertRaises(OutOfCredits):
            self.run_conversation(conversation())
        self.assertEqual(len(FakeClient.calls), 1)

    def test_an_empty_reply_is_retried_and_never_saved(self):
        conv = conversation()
        FakeClient.script = ["", "", "", "", ""]
        with self.assertRaises(EmptyResponseError):
            self.run_conversation(conv)
        self.assertEqual(len(FakeClient.calls), 5)
        self.assertFalse((self.out / conv.folder / "transcript.json").exists())

    def test_a_provider_error_turn_is_not_saved(self):
        conv = conversation()
        FakeClient.script = ["one", ("partial", "error")]
        with self.assertRaisesRegex(RuntimeError, "partial text discarded"):
            self.run_conversation(conv)
        self.assertEqual([t["text"] for t in self.saved(conv)["turns"]], ["one"])

    def test_out_of_credit_stops_at_once(self):
        FakeClient.script = [status_error(402)]
        with self.assertRaises(OutOfCredits):
            self.run_conversation(conversation())
        self.assertEqual(len(FakeClient.calls), 1)

    def test_a_server_error_is_retried(self):
        FakeClient.script = [status_error(503)]
        self.run_conversation(conversation())
        self.assertEqual(len(FakeClient.calls), 5)

    def test_each_request_waits_the_endpoints_timeout(self):
        patient = Endpoint("agent", "http://localhost:1234/v1", "not-needed", "local-model", timeout=1200.0)
        self.run_conversation(conversation(ep=patient))
        self.assertEqual({c["timeout"] for c in FakeClient.clients}, {1200.0})
        self.assertEqual({c["max_retries"] for c in FakeClient.clients}, {0})

    def test_a_timeout_change_does_not_block_a_resume(self):
        conv = conversation()
        FakeClient.script = ["one", Stop()]
        with self.assertRaises(Stop):
            self.run_conversation(conv)
        patient = Endpoint("agent", "http://localhost:1234/v1", "not-needed", "local-model", timeout=1200.0)
        self.assertEqual(self.run_conversation(conversation(ep=patient)), "done")

    def test_a_plain_server_gets_no_openrouter_fields(self):
        self.run_conversation(conversation())
        for call in FakeClient.calls:
            self.assertNotIn("extra_body", call)
            self.assertNotIn("reasoning_effort", call)
            self.assertIsInstance(call["messages"][0]["content"], str)

    def test_a_paper_model_on_openrouter_gets_its_settings(self):
        self.run_conversation(conversation(ep=OPENROUTER_OPUS))
        call = FakeClient.calls[0]
        settings = settings_for(OPENROUTER_OPUS)
        self.assertEqual(call["extra_body"], {"reasoning": settings.reasoning, "provider": settings.provider,
                                              "usage": {"include": True}})
        self.assertEqual(call["messages"][0]["content"][0]["cache_control"], {"type": "ephemeral"})


if __name__ == "__main__":
    unittest.main()
