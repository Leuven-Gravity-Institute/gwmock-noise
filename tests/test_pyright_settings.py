"""The files that pyright checks, as ``pyproject.toml`` names them."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pyright"]


def test_pyright_checks_the_whole_package() -> None:
    """Pyright passes when ``include`` matches nothing, so a wrong path would switch the check off unnoticed."""
    assert SETTINGS["include"] == ["src/gwmock_noise"]
    assert (ROOT / "src/gwmock_noise/__init__.py").is_file()
    # Any other key could switch checks off (typeCheckingMode, a report option) or leave files out (exclude, ignore).
    assert SETTINGS.keys() == {"include", "pythonVersion", "strict"}
    assert not (ROOT / "pyrightconfig.json").exists(), "pyright would read it instead of pyproject.toml"


def test_each_entry_of_the_strict_list_is_a_file() -> None:
    """Pyright ignores an entry that matches nothing, so a renamed file would leave strict mode unnoticed."""
    assert SETTINGS["strict"]
    assert [entry for entry in SETTINGS["strict"] if not (ROOT / entry).is_file()] == []
