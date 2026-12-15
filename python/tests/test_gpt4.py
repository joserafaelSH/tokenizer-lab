from pathlib import Path

import pytest
import tiktoken

from minitok.gpt4 import GPT4Tokenizer, bpe, recover_merges


@pytest.fixture(scope="module")
def ranks():
    return tiktoken.get_encoding("cl100k_base")._mergeable_ranks


@pytest.mark.parametrize(
    "token, expected",
    [
        (b" st", [b" ", b"st"]),
        (b"   ", [b"  ", b" "]),
        (b"indow", [b"ind", b"ow"]),
    ],
)
def test_bpe_splits_a_token_the_way_it_was_built(ranks, token, expected):
    assert bpe(ranks, token, ranks[token]) == expected


def test_bpe_with_a_tiny_table():
    ranks = {b"a": 0, b"b": 1, b"c": 2, b"ab": 3, b"abc": 4}
    assert bpe(ranks, b"abc", 4) == [b"ab", b"c"]
    assert bpe(ranks, b"abc", 3) == [b"a", b"b", b"c"]  # "ab" (rank 3) is not allowed yet


def test_recover_merges_with_a_tiny_table():
    ranks = {b"a": 0, b"b": 1, b"c": 2, b"ab": 3, b"abc": 4}
    assert recover_merges(ranks) == {(0, 1): 3, (3, 2): 4}


def test_recover_merges_gives_one_merge_per_token(ranks):
    merges = recover_merges(ranks)
    assert len(merges) == 100_000
    assert sorted(merges.values()) == list(range(256, 100_256))
    assert merges[(220, 267)] == 357  # " " + "st" -> " st"



@pytest.fixture(scope="module")
def gpt4():
    return GPT4Tokenizer()


@pytest.fixture(scope="module")
def enc():
    return tiktoken.get_encoding("cl100k_base")


def test_vocab_matches_tiktoken(gpt4, ranks):
    assert len(gpt4.vocab) == 100_256
    assert gpt4.vocab[0] == b"!"
    assert gpt4.vocab[1000] == b"indow"
    assert all(gpt4.vocab[rank] == token for token, rank in ranks.items())


def test_byte_shuffle(gpt4):
    assert gpt4.byte_shuffle[33] == 0       # "!"
    assert gpt4.byte_shuffle[97] == 64      # "a"
    assert gpt4.byte_shuffle[0] == 188


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello world!!!? (안녕하세요!) lol123 😉",
        "Kakashi Hatake (はたけ カカシ) is a ninja.",
        "def f(x):\n    return x ** 2\n\n\n",
        "1234567890   spaces\t\ttabs\r\nline",
        "I'M here, don't you’re",
    ],
)
def test_encode_matches_tiktoken(gpt4, enc, text):
    assert gpt4.encode(text) == enc.encode(text)
    assert gpt4.decode(gpt4.encode(text)) == text


def test_encode_matches_tiktoken_on_a_whole_file(gpt4, enc):
    path = Path(__file__).resolve().parents[2] / "data" / "kakashi_hatake.txt"
    text = path.read_text(encoding="utf-8")
    assert gpt4.encode(text) == enc.encode(text)


def test_gpt4_cannot_be_trained(gpt4):
    with pytest.raises(NotImplementedError):
        gpt4.train("hello", 300)


SPECIAL_TEXT = "<|endoftext|>hello world"


def test_the_exercise_example(gpt4):
    assert gpt4.encode(SPECIAL_TEXT, allowed_special="all") == [100257, 15339, 1917]


@pytest.mark.parametrize(
    "text",
    [
        SPECIAL_TEXT,
        "a<|endoftext|>b<|endoftext|>",
        "<|fim_prefix|>def f():<|fim_suffix|>\n<|fim_middle|>pass",
        "<|endoftext|><|endofprompt|>",
    ],
)
def test_special_tokens_match_tiktoken(gpt4, enc, text):
    assert gpt4.encode(text, allowed_special="all") == enc.encode(text, allowed_special="all")
    assert gpt4.decode(gpt4.encode(text, allowed_special="all")) == text


def test_only_listed_special_tokens_match_tiktoken(gpt4, enc):
    text = "<|fim_prefix|>x<|endoftext|>"
    allowed = {"<|endoftext|>"}
    assert gpt4.encode(text, allowed_special=allowed) == enc.encode(text, allowed_special=allowed, disallowed_special=())


def test_none_matches_tiktoken_plain_text(gpt4, enc):
    assert gpt4.encode(SPECIAL_TEXT, allowed_special="none") == enc.encode(SPECIAL_TEXT, disallowed_special=())


def test_special_text_is_refused_by_default_like_tiktoken(gpt4, enc):
    with pytest.raises(ValueError):
        enc.encode(SPECIAL_TEXT)
    with pytest.raises(ValueError):
        gpt4.encode(SPECIAL_TEXT)
