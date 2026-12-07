"""Seal the tests off from the developer's .env and shell settings.

Every test module that reads settings imports this first. Tests then set the
variables they need with mock.patch.dict, and nothing local leaks in.
"""
import os
from pathlib import Path

from agentmixerbench import config

config.DOTENV = Path(os.devnull)
for name in list(os.environ):
    if name.startswith(("AGENT_", "JUDGE_")):
        del os.environ[name]
