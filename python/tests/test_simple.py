import pytest

from minitok.simple import ByteTokenizer, CharTokenizer


@pytest.mark.parametrize("text", ["", "hello", "coração 안녕 😉"])
def test_round_trip(text):
    tok = ByteTokenizer()
    assert tok.decode(tok.encode(text)) == text


def test_ids_are_utf8_bytes():
    assert ByteTokenizer().encode("aç") == [97, 195, 167]


def test_character_split_across_ids_is_rebuilt():
    assert ByteTokenizer().decode([240, 159, 152, 137]) == "😉"


def test_incomplete_bytes_do_not_crash():
    assert ByteTokenizer().decode([240, 159]) == "\ufffd"


@pytest.mark.parametrize("text", ["", "hello", "coração 안녕 😉"])
def test_char_round_trip(text):
    tok = CharTokenizer()
    tok.train(text)
    assert tok.decode(tok.encode(text)) == text


def test_char_ids_follow_sorted_order():
    tok = CharTokenizer()
    tok.train("hello")  # e, h, l, o
    assert tok.encode("hello") == [1, 0, 2, 2, 3]


def test_char_unseen_character_raises():
    tok = CharTokenizer()
    tok.train("hello")
    with pytest.raises(KeyError):
        tok.encode("help")
