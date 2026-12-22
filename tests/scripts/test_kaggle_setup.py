"""Tests for the Kaggle session setup."""

import importlib.util
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("kaggle_setup", ROOT / "scripts" / "kaggle_setup.py")
kaggle_setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kaggle_setup)


def test_missing_and_empty_secrets_are_skipped(monkeypatch):
    secrets = {"A": "value", "B": "", "C": "  \n"}

    class UserSecretsClient:
        def get_secret(self, name):
            if name not in secrets:
                raise KeyError(name)
            return secrets[name]

    monkeypatch.setitem(sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=UserSecretsClient))
    for name in "ABCD":
        monkeypatch.setenv(name, "before")  # restored after the test

    assert kaggle_setup.load_secrets(("A", "B", "C", "D")) == ["A"]
    assert os.environ["A"] == "value"
    assert [os.environ[name] for name in "BCD"] == ["before"] * 3
