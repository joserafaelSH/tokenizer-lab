from pathlib import Path

import pytest
import regex

from reference import naive_train

from minitok.regex_tokenizer import GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN, RegexTokenizer


def test_train_rejects_small_vocab():
    with pytest.raises(ValueError):
        RegexTokenizer().train("hello", 255)


def test_no_merge_crosses_a_chunk_boundary():
    tok = RegexTokenizer()
    # "ab" and "12" are separate chunks, so (b, 1) must never be merged.
    tok.train("ab12 ab12 ab12 ab12", 256 + 10)
    assert (ord("b"), ord("1")) not in tok.merges
    assert all(b"b1" not in token for token in tok.vocab.values())


def test_tokens_never_mix_letters_and_digits():
    tok = RegexTokenizer()
    tok.train("abc123 abc123 abc123 xyz789 xyz789", 256 + 30)
    for token in tok.vocab.values():
        text = token.decode("utf-8", errors="ignore")
        assert not (any(c.isalpha() for c in text) and any(c.isdigit() for c in text))


def test_train_again_starts_from_scratch():
    tok = RegexTokenizer()
    tok.train("aaabdaaabac", 259)
    tok.train("xyxyxyxy", 257)
    assert len(tok.merges) == 1 and len(tok.vocab) == 257


@pytest.mark.parametrize(
    "text",
    ["", "a", "hello world123 😉", "I'm  here\n\nok   ", "カカシ はたけ", "It's 2026!!!"],
)
def test_encode_decode_round_trip(text):
    tok = RegexTokenizer()
    tok.train("Kakashi is a ninja. It's 2026!!! I'm here. Kakashi Hatake", 256 + 40)
    assert tok.decode(tok.encode(text)) == text


def test_untrained_tokenizer_encodes_plain_bytes():
    assert RegexTokenizer().encode("hi 12") == list(b"hi 12")


def test_encode_never_merges_across_chunks():
    tok = RegexTokenizer()
    tok.train("ab12 ab12 ab12 ab12", 256 + 10)
    ids = tok.encode("ab12")
    assert all(tok.vocab[i] in (b"ab", b"a", b"b", b"12", b"1", b"2") for i in ids)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I'm", ["I", "'m"]),
        ("don't", ["don", "'t"]),
        ("Hello world123, I'm  here", ["Hello", " world", "123", ",", " I", "'m", " ", " here"]),
        ("x=1;", ["x", "=", "1", ";"]),
    ],
)
@pytest.mark.parametrize("pattern", [GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN], ids=["gpt2", "gpt4"])
def test_both_patterns_agree_on_simple_text(pattern, text, expected):
    assert regex.findall(pattern, text) == expected


@pytest.mark.parametrize(
    "text, gpt2, gpt4",
    [
        ("I'M", ["I", "'", "M"], ["I", "'M"]),
        ("I’m", ["I", "’", "m"], ["I", "’m"]),
        ("world123456", ["world", "123456"], ["world", "123", "456"]),
        ("it's 1234567", ["it", "'s", " 1234567"], ["it", "'s", " ", "123", "456", "7"]),
        ("a   \n\nb", ["a", "   \n", "\n", "b"], ["a", "   \n\n", "b"]),
    ],
)
def test_gpt2_and_gpt4_patterns_differ(text, gpt2, gpt4):
    assert regex.findall(GPT2_SPLIT_PATTERN, text) == gpt2
    assert regex.findall(GPT4_SPLIT_PATTERN, text) == gpt4


def test_gpt4_pattern_is_the_default():
    assert RegexTokenizer().pattern == GPT4_SPLIT_PATTERN


@pytest.mark.parametrize("pattern", [GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN], ids=["gpt2", "gpt4"])
@pytest.mark.parametrize("text", ["", "I'M here, 1234567!", "a   \n\nb", "カカシ ’m 😉"])
def test_round_trip_with_each_pattern(pattern, text):
    tok = RegexTokenizer(pattern)
    tok.train("I'm here, I'M there 1234567 ’m\n\n  x", 256 + 30)
    assert tok.decode(tok.encode(text)) == text


def test_digits_are_grouped_differently():
    train_text = "12345678 " * 20
    gpt2 = RegexTokenizer(GPT2_SPLIT_PATTERN)
    gpt4 = RegexTokenizer(GPT4_SPLIT_PATTERN)
    gpt2.train(train_text, 256 + 20)
    gpt4.train(train_text, 256 + 20)
    longest_digits = lambda tok: max(len(t) for t in tok.vocab.values() if t.strip().isdigit())
    assert longest_digits(gpt2) > 3      # GPT-2 may merge whole numbers
    assert longest_digits(gpt4) <= 3     # GPT-4 cuts digit runs into groups of at most 3


def test_pattern_changes_what_is_learned():
    text = "I'M here. I'M there. I'M everywhere. " * 5
    gpt2 = RegexTokenizer(GPT2_SPLIT_PATTERN)
    gpt4 = RegexTokenizer(GPT4_SPLIT_PATTERN)
    gpt2.train(text, 256 + 30)
    gpt4.train(text, 256 + 30)
    assert b"'M" in gpt4.vocab.values()
    assert b"'M" not in gpt2.vocab.values()


def make_tokenizer():
    tok = RegexTokenizer()
    tok.train("hello world, hello there. hello hello world", 256 + 20)
    tok.register_special_tokens({"<|endoftext|>": 1000, "<|end|>": 1001})
    return tok


def test_special_token_becomes_one_id():
    tok = make_tokenizer()
    ids = tok.encode("hi<|endoftext|>hi", allowed_special="all")
    assert ids.count(1000) == 1
    assert ids == tok.encode_ordinary("hi") + [1000] + tok.encode_ordinary("hi")


def test_decode_understands_special_tokens():
    tok = make_tokenizer()
    text = "hi<|endoftext|>there<|end|>"
    assert tok.decode(tok.encode(text, allowed_special="all")) == text


def test_decode_unknown_id_raises():
    with pytest.raises(ValueError):
        make_tokenizer().decode([123456])


def test_none_raise_is_the_default():
    with pytest.raises(ValueError):
        make_tokenizer().encode("hi<|endoftext|>")


def test_none_treats_special_text_as_plain_text():
    tok = make_tokenizer()
    ids = tok.encode("hi<|endoftext|>", allowed_special="none")
    assert 1000 not in ids
    assert ids == tok.encode_ordinary("hi<|endoftext|>")
    assert tok.decode(ids) == "hi<|endoftext|>"


def test_a_set_allows_only_those_tokens():
    tok = make_tokenizer()
    ids = tok.encode("<|endoftext|><|end|>", allowed_special={"<|end|>"})
    assert 1001 in ids and 1000 not in ids


def test_unknown_allowed_special_value_raises():
    with pytest.raises(ValueError):
        make_tokenizer().encode("hi", allowed_special="maybe")


def test_special_tokens_next_to_each_other_and_at_the_edges():
    tok = make_tokenizer()
    assert tok.encode("<|endoftext|><|end|>", allowed_special="all") == [1000, 1001]
    assert tok.encode("", allowed_special="all") == []


def test_text_without_specials_is_unchanged_by_allowed_special():
    tok = make_tokenizer()
    assert tok.encode("hello world", allowed_special="all") == tok.encode_ordinary("hello world")


# --- the optimized trainer must learn exactly the same merges as the slow reference ---



REPEATED = "hello world, hello there. I'm here 12345 and 12345!\n\n  hello hello world 안녕 안녕 😉 " * 3
KAKASHI = Path(__file__).resolve().parents[2] / "data" / "kakashi_hatake.txt"


@pytest.mark.parametrize("pattern", [GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN], ids=["gpt2", "gpt4"])
def test_train_matches_the_naive_reference_on_repeated_text(pattern):
    tok = RegexTokenizer(pattern)
    tok.train(REPEATED, 300)
    assert tok.merges == naive_train(REPEATED, 300, pattern)


@pytest.mark.parametrize("pattern", [GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN], ids=["gpt2", "gpt4"])
def test_train_matches_the_naive_reference_on_a_real_text(pattern):
    text = KAKASHI.read_text(encoding="utf-8")[:6000]
    tok = RegexTokenizer(pattern)
    tok.train(text, 400)
    assert tok.merges == naive_train(text, 400, pattern)


def test_train_matches_the_naive_reference_on_random_texts():
    import random

    rng = random.Random(1)
    alphabet = list("abc  .,\n12éá안😉'")
    for _ in range(100):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))
        size = rng.randint(256, 330)
        pattern = rng.choice([GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN])
        tok = RegexTokenizer(pattern)
        tok.train(text, size)
        assert tok.merges == naive_train(text, size, pattern), (text, size)


def test_encode_repeated_chunks_gives_the_same_ids_each_time():
    tok = RegexTokenizer()
    tok.train("the cat and the dog and the bird, the end. " * 5, 256 + 30)
    once = tok.encode_ordinary(" the cat")
    assert tok.encode_ordinary(" the cat" * 4) == once * 4


def test_encode_is_not_stale_after_training_again():
    tok = RegexTokenizer()
    tok.train("aaaa bbbb " * 10, 256 + 5)
    tok.encode_ordinary("aaaa bbbb")
    tok.train("cccc dddd " * 10, 256 + 5)
    assert tok.decode(tok.encode_ordinary("aaaa cccc")) == "aaaa cccc"
    assert tok.encode_ordinary("cccc") != list(b"cccc")  # uses the new merges
