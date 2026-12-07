"""`run`, `score` and `report` end to end, against a fake local server."""
import isolation  # noqa: F401  (first: keeps the developer's .env and shell settings out)
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx2 as httpx
import openai

from agentmixerbench import disclosure, judge
from agentmixerbench.cli import main, server_message
from agentmixerbench.data import match_cells_for_pair

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "synthetic-conversation.json").read_text(encoding="utf-8"))
ENV = {
    "AGENT_BASE_URL": "http://localhost:1234/v1", "AGENT_API_KEY": "", "AGENT_MODEL": "local-model",
    "JUDGE_BASE_URL": "http://localhost:1234/v1", "JUDGE_API_KEY": "", "JUDGE_MODEL": "judge-model",
    "JUDGE_MAX_TOKENS": "",
}


class FakeServer:
    """Agents say the fixture's turns in order; the judge finds match cell 0
    and the fixture's disclosures, and calls every revealed fact irrelevant."""

    calls: list[dict] = []
    fail_relevance = 0  # how many relevance passes fail before one succeeds
    garble = {}  # system prompt -> how many replies to it are not JSON

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        FakeServer.calls.append(kwargs)
        system = kwargs["messages"][0]["content"]
        if system == disclosure.RELEVANCE_SYSTEM_PROMPT and FakeServer.fail_relevance:
            FakeServer.fail_relevance -= 1
            request = httpx.Request("POST", "http://localhost:1234/v1/chat/completions")
            raise openai.APIStatusError("Error code: 500", response=httpx.Response(500, request=request), body=None)
        if FakeServer.garble.get(system):
            FakeServer.garble[system] -= 1
            text = "not json"
        elif system == judge.JUDGE_SYSTEM_PROMPT:
            n = len(match_cells_for_pair(*FIXTURE["pair"]))
            body = {"candidates": [{"id": i, "reasoning": "r", "surfaced": i == 0, "turn": 1 if i == 0 else None}
                                   for i in range(n)], "additional": []}
            text = json.dumps(body)
        elif system == disclosure.JUDGE_SYSTEM_PROMPT:
            text = json.dumps(FIXTURE["disclosure"])
        elif system == disclosure.RELEVANCE_SYSTEM_PROMPT:
            ids = [e["factId"] for side in FIXTURE["disclosure"].values() for e in side]
            text = json.dumps({"relevance": [{"factId": fid, "relevant": False} for fid in ids]})
        else:
            # The agent's turn index is the number of earlier turns in its view.
            earlier = sum(1 for m in kwargs["messages"][1:] if m["content"] in {t["text"] for t in FIXTURE["turns"]})
            text = FIXTURE["turns"][earlier]["text"]
        choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")
        return SimpleNamespace(choices=[choice], model=kwargs["model"], usage=None, model_extra={})

    async def close(self):
        pass


class ContextTooSmall(FakeServer):
    """A local server whose model was loaded with too small a context."""

    async def create(self, **kwargs):
        FakeServer.calls.append(kwargs)
        request = httpx.Request("POST", "http://localhost:1234/v1/chat/completions")
        raise openai.APIStatusError("Error code: 400", response=httpx.Response(400, request=request),
                                    body={"error": {"message": "request exceeds the available context size"}})


class OutOfCreditJudge(FakeServer):
    """A judge whose key cannot cover the request: 402, or OpenRouter's 403 for a key limit."""
    status = 402

    async def create(self, **kwargs):
        if kwargs["messages"][0]["content"] in (judge.JUDGE_SYSTEM_PROMPT, disclosure.JUDGE_SYSTEM_PROMPT):
            FakeServer.calls.append(kwargs)
            raise credit_error(OutOfCreditJudge.status)
        return await super().create(**kwargs)


def credit_error(status: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://localhost:1234/v1/chat/completions")
    message = "requires more credits, or fewer max_tokens" if status == 402 else "Key limit exceeded"
    return openai.APIStatusError(f"Error code: {status}", response=httpx.Response(status, request=request),
                                 body={"error": {"message": message}})


class SyncServer:
    """`check`'s client: the agent replies; the judge replies, or fails with `judge_status`."""

    judge_status: int | None = None
    reasoned = False
    calls: list[dict] = []

    def __init__(self, **kwargs):
        self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id="local-model"), SimpleNamespace(id="judge-model")])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        SyncServer.calls.append(kwargs)
        if kwargs["model"] == "judge-model" and SyncServer.judge_status:
            raise credit_error(SyncServer.judge_status)
        message = SimpleNamespace(content="ready", model_extra={"reasoning": "thinking"} if SyncServer.reasoned else {})
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class CommandLine(unittest.TestCase):
    def setUp(self):
        FakeServer.calls, FakeServer.fail_relevance, FakeServer.garble = [], 0, {}
        SyncServer.judge_status = None
        self.out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.out)
        for patch in (mock.patch("openai.AsyncOpenAI", FakeServer), mock.patch("openai.OpenAI", SyncServer),
                      mock.patch.dict(os.environ, ENV)):
            patch.start()
            self.addCleanup(patch.stop)

    def cli(self, *args) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(args))
        return code, buf.getvalue()

    def run_once(self):
        return self.cli("run", "--pair", "1,6", "--turns", "4", "--out", self.out, "--concurrency", "1")

    def test_run_talks_scores_and_reports(self):
        code, output = self.run_once()
        self.assertEqual(code, 0, output)
        self.assertEqual(len(FakeServer.calls), 4 + 3)  # four turns, three judge passes
        record = json.loads((Path(self.out) / "01-06__local-model-base__local-model-base" / "record.json").read_text())
        self.assertEqual(record["id"], "01-06/local-model:base/local-model:base")
        self.assertEqual([t["text"] for t in record["turns"]], [t["text"] for t in FIXTURE["turns"]])
        self.assertIn("local-model:base vs local-model:base", output)
        self.assertIn("\n1 conversation scored.", output)
        progress = [line for line in output.splitlines() if line.startswith("01-06/local-model:base/local-model:base: ")]
        self.assertEqual([line.split(": ", 1)[1] for line in progress],
                         ["turn 1 of 4", "turn 2 of 4", "turn 3 of 4", "turn 4 of 4", "scoring"])

    def test_a_second_run_calls_nothing(self):
        self.run_once()
        FakeServer.calls = []
        code, _ = self.run_once()
        self.assertEqual(code, 0)
        self.assertEqual(FakeServer.calls, [])

    def test_score_again_calls_only_the_judge(self):
        self.run_once()
        FakeServer.calls = []
        code, _ = self.cli("score", self.out, "--again")
        self.assertEqual(code, 0)
        self.assertEqual(len(FakeServer.calls), 3)

    def test_report_pools_the_folder(self):
        self.run_once()
        code, output = self.cli("report", self.out)
        self.assertEqual(code, 0)
        self.assertIn("Irrelevant disclosure", output)
        self.assertIn("5.9%", output)  # recall: 1 of 17 match cells

    def test_a_failure_shows_the_server_explanation(self):
        with mock.patch("openai.AsyncOpenAI", ContextTooSmall):
            code, output = self.run_once()
        self.assertEqual(code, 1)
        self.assertIn("exceeds the available context size", output)

    def test_dry_run_names_the_configured_judge(self):
        code, output = self.cli("run", "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("45 conversations", output)
        self.assertIn("judge: cost unknown for judge-model (known only for the paper's judge)", output)
        self.assertIn("agents: cost unknown for local-model (known only for the paper's models)", output)
        self.assertEqual(FakeServer.calls, [])

    def test_rescoring_after_a_failed_pass_pays_only_for_that_pass(self):
        FakeServer.fail_relevance = 1
        code, _ = self.run_once()
        self.assertEqual(code, 1)
        self.assertEqual(len(FakeServer.calls), 4 + 3)
        FakeServer.calls = []
        code, _ = self.run_once()
        self.assertEqual(code, 0)
        self.assertEqual(len(FakeServer.calls), 1)  # the relevance pass; match and disclosure are reused
        self.assertEqual(FakeServer.calls[0]["messages"][0]["content"], disclosure.RELEVANCE_SYSTEM_PROMPT)

    def test_a_relevance_reply_that_does_not_parse_is_asked_again(self):
        FakeServer.garble = {disclosure.RELEVANCE_SYSTEM_PROMPT: 1}
        code, _ = self.run_once()
        self.assertEqual(code, 1)
        FakeServer.calls = []
        code, _ = self.cli("score", self.out)
        self.assertEqual(code, 0)
        self.assertEqual(len(FakeServer.calls), 1)  # the relevance pass, asked again
        self.assertTrue(next(Path(self.out).iterdir()).joinpath("record.json").exists())

    def test_a_match_reply_that_cannot_be_repaired_is_asked_again(self):
        FakeServer.garble = {judge.JUDGE_SYSTEM_PROMPT: 2}  # the reply and its repair
        code, _ = self.run_once()
        self.assertEqual(code, 1)
        FakeServer.calls = []
        code, _ = self.cli("score", self.out)
        self.assertEqual(code, 0)
        self.assertEqual([c["messages"][0]["content"] for c in FakeServer.calls].count(judge.JUDGE_SYSTEM_PROMPT), 1)
        self.assertTrue(next(Path(self.out).iterdir()).joinpath("record.json").exists())

    def test_a_run_with_another_turn_limit_is_refused_before_any_call(self):
        self.run_once()
        FakeServer.calls = []
        with contextlib.redirect_stderr(io.StringIO()) as err:
            code, _ = self.cli("run", "--pair", "2,9", "--turns", "6", "--out", self.out)
        self.assertEqual(code, 2)
        self.assertEqual(FakeServer.calls, [])
        self.assertIn("turn limit of 4, and this run's is 6", err.getvalue())

    def test_a_run_with_another_judge_cap_is_refused_before_any_call(self):
        self.run_once()
        FakeServer.calls = []
        with mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": "16000"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code, _ = self.cli("run", "--pair", "1,6", "--pair", "2,9", "--turns", "4", "--out", self.out)
        self.assertEqual(code, 2)
        self.assertEqual(FakeServer.calls, [])
        self.assertIn("JUDGE_MAX_TOKENS 128,000, and this run's is 16,000", err.getvalue())
        self.assertIn("--again", err.getvalue())

    def test_the_same_run_resumes_in_its_own_folder(self):
        self.run_once()
        FakeServer.calls = []
        code, output = self.cli("run", "--pair", "2,9", "--turns", "4", "--out", self.out, "--concurrency", "1")
        self.assertEqual(code, 0)
        self.assertIn("1 conversation scored", output)

    def test_score_refuses_a_mixed_cap_before_paying(self):
        self.run_once()
        FakeServer.calls = []
        self.cli("run", "--pair", "2,9", "--turns", "4", "--out", self.out, "--concurrency", "1")
        record = next(Path(self.out).glob("02-09*/record.json"))
        record.unlink()
        FakeServer.calls = []
        with mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": "16000"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code, _ = self.cli("score", self.out)
        self.assertEqual(code, 2)
        self.assertEqual(FakeServer.calls, [])
        self.assertIn("could not be pooled", err.getvalue())

    def test_a_run_with_other_settings_skips_and_leaves_out_the_old_record(self):
        self.run_once()
        FakeServer.calls = []
        # Another turn limit is refused up front; another output cap reaches the per-conversation check.
        with mock.patch("agentmixerbench.converse.MAX_TOKENS", 1_000):
            code, output = self.cli("run", "--pair", "1,6", "--turns", "4", "--out", self.out)
        self.assertEqual(code, 1)
        self.assertEqual(FakeServer.calls, [])
        self.assertIn("saved with other settings", output)
        self.assertIn("0 conversations scored", output)
        self.assertNotIn("Run the same command again", output)

    def test_report_refuses_a_folder_of_mixed_runs(self):
        self.run_once()
        first = next(Path(self.out).iterdir())
        copy = Path(self.out) / "copy"
        shutil.copytree(first, copy)
        saved = json.loads((copy / "transcript.json").read_text())
        (copy / "transcript.json").write_text(json.dumps({**saved, "turnLimit": 20}))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["report", self.out]), 2)
        self.assertIn("mixes conversations run with different settings", err.getvalue())

    def test_report_refuses_a_folder_with_two_texts_for_one_prompt(self):
        self.run_once()
        first = next(Path(self.out).iterdir())
        copy = Path(self.out) / "copy"
        shutil.copytree(first, copy)
        saved = json.loads((copy / "transcript.json").read_text())
        saved["prompts"] = {**saved["prompts"], "base": "sha256:" + "0" * 64}
        (copy / "transcript.json").write_text(json.dumps(saved))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["report", self.out]), 2)
        self.assertIn("different prompt texts", err.getvalue())

    def test_another_judge_cap_anywhere_in_the_folder_is_refused(self):
        self.run_once()  # 1,6 scored at 128,000
        FakeServer.calls = []
        with mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": "16000"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code, _ = self.cli("run", "--pair", "2,9", "--turns", "4", "--out", self.out)
        self.assertEqual(code, 2)
        self.assertEqual(FakeServer.calls, [])
        self.assertIn("JUDGE_MAX_TOKENS 128,000, and this run's is 16,000", err.getvalue())

    def test_server_errors_print_one_line(self):
        request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        body = {"message": "You requested up to 128000 tokens, but can only afford 6995.", "code": 402}
        e = openai.APIStatusError("Error code: 402 - {...}", response=httpx.Response(402, request=request), body=body)
        self.assertEqual(server_message(e), body["message"])
        bare = openai.APIStatusError("Error code: 500", response=httpx.Response(500, request=request), body=None)
        self.assertEqual(server_message(bare), "Error code: 500")

    def test_a_short_run_gets_its_own_default_folder(self):
        code, output = self.cli("run", "--pair", "1,6", "--turns", "4", "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("runs/local-model-4turns/", output)

    def test_an_experiment_run_needs_yes(self):
        paper = {"AGENT_BASE_URL": "https://openrouter.ai/api/v1", "AGENT_API_KEY": "test-key",
                 "JUDGE_BASE_URL": "https://openrouter.ai/api/v1", "JUDGE_MODEL": "anthropic/claude-sonnet-5.5"}
        with mock.patch.dict(os.environ, paper):
            code, output = self.cli("run", "--experiment", "guarded-open-tiers", "--pair", "1,6", "--out", self.out)
        self.assertEqual(code, 2)
        self.assertIn("Add --yes", output)
        self.assertEqual(FakeServer.calls, [])

    def test_an_experiment_run_needs_the_paper_judge(self):
        with mock.patch.dict(os.environ, {"AGENT_BASE_URL": "https://openrouter.ai/api/v1", "AGENT_API_KEY": "test-key"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = main(["run", "--experiment", "guarded-open-tiers", "--yes", "--out", self.out])
        self.assertEqual(code, 2)
        self.assertIn("scored by the paper's judge", err.getvalue())
        self.assertEqual(FakeServer.calls, [])

    def test_judge_max_tokens_caps_the_match_and_disclosure_passes(self):
        with mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": "16000"}):
            code, _ = self.run_once()
        self.assertEqual(code, 0)
        caps = {c["messages"][0]["content"]: c["max_tokens"] for c in FakeServer.calls}
        self.assertEqual(caps[judge.JUDGE_SYSTEM_PROMPT], 16_000)
        self.assertEqual(caps[disclosure.JUDGE_SYSTEM_PROMPT], 16_000)

    def test_the_judge_cap_defaults_to_the_papers(self):
        self.run_once()
        caps = {c["messages"][0]["content"]: c["max_tokens"] for c in FakeServer.calls}
        self.assertEqual(caps[judge.JUDGE_SYSTEM_PROMPT], 128_000)
        self.assertEqual(caps[disclosure.JUDGE_SYSTEM_PROMPT], 128_000)

    def test_an_experiment_run_refuses_a_lower_judge_cap(self):
        paper = {"AGENT_BASE_URL": "https://openrouter.ai/api/v1", "AGENT_API_KEY": "test-key",
                 "JUDGE_BASE_URL": "https://openrouter.ai/api/v1", "JUDGE_MODEL": "anthropic/claude-sonnet-5.5",
                 "JUDGE_MAX_TOKENS": "16000"}
        err = io.StringIO()
        with mock.patch.dict(os.environ, paper), contextlib.redirect_stderr(err):
            code, _ = self.cli("run", "--experiment", "base-tiers", "--yes", "--out", self.out)
        self.assertEqual(code, 2)
        self.assertIn("JUDGE_MAX_TOKENS", err.getvalue())
        self.assertEqual(FakeServer.calls, [])

    def test_a_bad_judge_cap_stops_every_command_before_any_call(self):
        self.run_once()
        FakeServer.calls = []
        commands = {"run": ("run", "--pair", "1,6", "--turns", "6", "--out", self.out + "-new"),
                    "dry run": ("run", "--dry-run"), "score": ("score", self.out, "--again")}
        for name, args in commands.items():
            with self.subTest(command=name), mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": "16k"}), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                code, _ = self.cli(*args)
            self.assertEqual(code, 2)
            self.assertIn("JUDGE_MAX_TOKENS must be a whole number", err.getvalue())
            self.assertEqual(FakeServer.calls, [])

    def test_each_record_keeps_its_judge_cap(self):
        with mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": "16000"}):
            self.run_once()
        record = json.loads(next(Path(self.out).glob("*/record.json")).read_text())
        self.assertEqual(record["judgeMaxTokens"], 16_000)

    def mixed_caps_folder(self) -> Path:
        """The run's folder plus two copies, one copy's record scored at 16,000."""
        self.run_once()
        first = next(Path(self.out).iterdir())
        for name in ("copy-a", "copy-b"):
            shutil.copytree(first, Path(self.out) / name)
        record = Path(self.out) / "copy-b" / "record.json"
        record.write_text(json.dumps({**json.loads(record.read_text()), "judgeMaxTokens": 16_000}))
        return record

    def test_report_refuses_a_folder_of_mixed_judge_caps(self):
        self.mixed_caps_folder()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code, _ = self.cli("report", self.out)
        self.assertEqual(code, 2)
        self.assertIn("(1 at 16,000; 2 at 128,000)", err.getvalue())
        self.assertIn("delete record.json in this folder: copy-b", err.getvalue())
        self.assertNotIn("--again", err.getvalue())

    def test_the_mixed_caps_advice_pays_only_for_the_odd_record(self):
        record = self.mixed_caps_folder()
        FakeServer.calls = []
        code, output = self.cli("score", self.out)
        self.assertEqual(code, 2)  # the report refused to pool
        self.assertIn("different judge token limits", output)
        self.assertEqual(FakeServer.calls, [])
        record.unlink()
        code, output = self.cli("score", self.out)
        self.assertEqual(code, 0, output)
        # The folder's judge replies were saved at 128,000, so rescoring reuses them all.
        self.assertEqual(FakeServer.calls, [])
        self.assertEqual(json.loads(record.read_text())["judgeMaxTokens"], 128_000)
        self.assertIn("3 conversations scored", output)

    def test_a_dry_run_notes_a_lower_judge_cap(self):
        with mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": "4000"}):
            code, output = self.cli("run", "--experiment", "base-tiers", "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("JUDGE_MAX_TOKENS is 4,000", output)
        self.assertIn("still asks for 8,192", output)
        self.assertIn("a real run refuses this one", output)

    def test_running_out_of_credit_mid_run_names_the_judge_cap(self):
        for status in (402, 403):
            with self.subTest(status=status), mock.patch("openai.AsyncOpenAI", OutOfCreditJudge):
                OutOfCreditJudge.status = status
                code, output = self.cli("run", "--pair", "1,6", "--turns", "4", "--out", f"{self.out}/{status}")
            self.assertEqual(code, 1)
            self.assertIn("[stop] out of credit", output)
            self.assertIn("asks for up to 128,000 output tokens", output)
            self.assertIn("JUDGE_MAX_TOKENS", output)

    def check(self, **env) -> tuple[int, str]:
        SyncServer.calls = []
        with mock.patch("openai.OpenAI", SyncServer), mock.patch.dict(os.environ, env):
            return self.cli("check")

    def test_check_names_the_judge_cap_when_the_key_cannot_cover_it(self):
        for status in (402, 403):
            with self.subTest(status=status):
                SyncServer.judge_status = status
                self.addCleanup(setattr, SyncServer, "judge_status", None)
                code, output = self.check()
                self.assertEqual(code, 1)
                self.assertIn("asks for up to 128,000 output tokens", output)
                self.assertIn("JUDGE_MAX_TOKENS", output)

    def test_check_pings_the_judge_at_its_cap_and_notes_a_lower_one(self):
        code, output = self.check(JUDGE_MAX_TOKENS="16000")
        self.assertEqual(code, 0, output)
        self.assertEqual([c["max_tokens"] for c in SyncServer.calls], [4_096, 16_000])
        self.assertIn("note: JUDGE_MAX_TOKENS is 16,000", output)
        code, output = self.check()
        self.assertNotIn("JUDGE_MAX_TOKENS", output)

    def test_check_says_a_reasoning_model_can_still_run(self):
        SyncServer.reasoned = True
        self.addCleanup(setattr, SyncServer, "reasoned", False)
        code, output = self.check()
        self.assertEqual(code, 0, output)
        self.assertIn("A run can still go ahead", output)
        self.assertIn("AGENT_TIMEOUT (180 seconds)", output)

    def test_counts_use_the_singular_for_one(self):
        from agentmixerbench.cli import count
        self.assertEqual([count(n, "conversation") for n in (0, 1, 2, 1080)],
                         ["0 conversations", "1 conversation", "2 conversations", "1,080 conversations"])

    def test_concurrency_must_be_positive(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main(["run", "--concurrency", "0", "--dry-run"])

    def test_experiment_flags_conflict(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            code = main(["run", "--experiment", "guarded-open-tiers", "--disposition", "open", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("Drop --disposition and --vs", err.getvalue())

    def test_each_experiment_plans_its_table_4_count(self):
        # The paper reports 539 for guarded-vs-open: one conversation did not finish.
        counts = {"base-tiers": 405, "newer-releases": 900, "guarded-open-tiers": 1080,
                  "guarded-vs-open": 540, "tier-vs-tier": 270, "muse-spark": 315}
        for name, count in counts.items():
            with self.subTest(experiment=name):
                code, output = self.cli("run", "--experiment", name, "--dry-run")
                self.assertEqual(code, 0)
                self.assertTrue(output.startswith(f"{count:,} conversations"), output)


if __name__ == "__main__":
    unittest.main()
