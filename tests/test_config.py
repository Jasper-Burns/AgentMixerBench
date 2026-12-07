"""Endpoint settings from the environment."""
import isolation  # noqa: F401  (first: keeps the developer's .env and shell settings out)
import os
import unittest
from unittest import mock

from agentmixerbench.config import DEFAULT_TIMEOUT, PAPER_JUDGE_MAX_TOKENS, ConfigError, endpoint, judge_max_tokens

LOCAL_JUDGE = {"JUDGE_BASE_URL": "http://localhost:1234/v1", "JUDGE_API_KEY": "", "JUDGE_MODEL": "judge-model"}


class Timeouts(unittest.TestCase):
    def judge(self, **extra):
        with mock.patch.dict(os.environ, {**LOCAL_JUDGE, "JUDGE_TIMEOUT": "", **extra}):
            return endpoint("judge")

    def test_the_default_is_the_papers(self):
        self.assertEqual(self.judge().timeout, DEFAULT_TIMEOUT)
        self.assertEqual(DEFAULT_TIMEOUT, 180.0)

    def test_a_timeout_can_be_raised(self):
        self.assertEqual(self.judge(JUDGE_TIMEOUT="1200").timeout, 1200.0)

    def test_a_bad_timeout_fails(self):
        for bad in ("soon", "0", "-5"):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                self.judge(JUDGE_TIMEOUT=bad)


class JudgeMaxTokens(unittest.TestCase):
    def tokens(self, value: str) -> int:
        with mock.patch.dict(os.environ, {"JUDGE_MAX_TOKENS": value}):
            return judge_max_tokens()

    def test_the_default_is_the_papers(self):
        self.assertEqual(self.tokens(""), PAPER_JUDGE_MAX_TOKENS)
        self.assertEqual(PAPER_JUDGE_MAX_TOKENS, 128_000)

    def test_the_cap_can_be_lowered(self):
        self.assertEqual(self.tokens("16000"), 16_000)

    def test_a_bad_cap_fails(self):
        for bad in ("lots", "1.5", "0", "-1"):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                self.tokens(bad)


if __name__ == "__main__":
    unittest.main()
