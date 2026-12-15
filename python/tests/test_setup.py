from pathlib import Path

import regex
import tiktoken

import minitok

DATA = Path(__file__).resolve().parents[2] / "data" / "kakashi_hatake.txt"


def test_package_imports():
    assert minitok.__doc__


def test_regex_supports_unicode_classes():
    assert regex.findall(r"\p{L}+", "olá 123 안녕") == ["olá", "안녕"]


def test_tiktoken_is_installed():
    assert tiktoken.__version__


def test_training_text_is_readable():
    assert len(DATA.read_text(encoding="utf-8")) > 10_000
