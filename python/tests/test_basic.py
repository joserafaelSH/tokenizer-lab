import pytest

from minitok.basic import BasicTokenizer, get_stats, merge


def test_get_stats_counts_adjacent_pairs():
    assert get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}


@pytest.mark.parametrize("ids", [[], [5]])
def test_get_stats_without_pairs(ids):
    assert get_stats(ids) == {}


@pytest.mark.parametrize(
    "ids, pair, expected",
    [
        ([1, 2, 3, 1, 2], (1, 2), [4, 3, 4]),
        ([1, 1, 1], (1, 1), [4, 1]),
        ([1, 2, 1], (1, 2), [4, 1]),
        ([5], (1, 2), [5]),
        ([], (1, 2), []),
    ],
)
def test_merge(ids, pair, expected):
    assert merge(ids, pair, 4) == expected


def test_merge_does_not_change_its_input():
    ids = [1, 2, 3]
    merge(ids, (1, 2), 4)
    assert ids == [1, 2, 3]


def test_train_learns_expected_merges():
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3)
    assert tok.merges == {(97, 97): 256, (256, 97): 257, (257, 98): 258}
    assert tok.decode([258, 100, 258, 97, 99]) == "aaabdaaabac"


@pytest.mark.parametrize("text", ["", "a"])
def test_train_stops_when_there_are_no_pairs(text):
    tok = BasicTokenizer()
    tok.train(text, 300)
    assert tok.merges == {}


def test_train_again_starts_from_scratch():
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 259)
    tok.train("xyxyxyxy", 257)
    assert tok.merges == {(120, 121): 256}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("aaabdaaabac", [258, 100, 258, 97, 99]),
        ("aaab", [258]),
        ("xyz", [120, 121, 122]),
        ("a", [97]),
        ("", []),
    ],
)
def test_encode(text, expected):
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3)
    assert tok.encode(text) == expected


def test_encode_decode_round_trip():
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3)
    text = "aaab coração 안녕 😉"
    assert tok.decode(tok.encode(text)) == text


def test_untrained_tokenizer_encodes_plain_bytes():
    assert BasicTokenizer().encode("hello") == list(b"hello")


def test_encode_merges_known_pairs_even_if_an_unknown_pair_is_more_frequent():
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3)
    assert tok.encode("xyxyaa") == [120, 121, 120, 121, 256]


def test_load_rebuilds_merges_and_vocab(tmp_path):
    path = tmp_path / "toy.model"
    path.write_text("97 97\n256 97\n257 98\n", encoding="utf-8")
    tok = BasicTokenizer()
    tok.train("xyxyxyxy", 258)  # load must replace this
    tok.load(path)
    assert tok.merges == {(97, 97): 256, (256, 97): 257, (257, 98): 258}
    assert len(tok.vocab) == 259
    assert tok.vocab[258] == b"aaab"


def test_save_writes_one_merge_per_line(tmp_path):
    path = tmp_path / "toy.model"
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 259)
    tok.save(path)
    assert path.read_text(encoding="utf-8") == "97 97\n256 97\n257 98\n"


def test_saved_model_loads_identically(tmp_path):
    path = tmp_path / "toy.model"
    tok = BasicTokenizer()
    tok.train("coração 안녕 😉 coração", 280)
    tok.save(path)
    loaded = BasicTokenizer()
    loaded.load(path)
    assert loaded.merges == tok.merges
    assert loaded.vocab == tok.vocab


def test_vocab_file_has_one_line_per_merge(tmp_path):
    tok = BasicTokenizer()
    tok.train("a\nb\r\na\nb\r\na\nb\r\n", 262)
    tok.save(tmp_path / "newlines.model")
    lines = (tmp_path / "newlines.vocab").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(tok.merges)


def test_get_stats_weight():
    assert get_stats([1, 2, 1, 2], weight=5) == {(1, 2): 10, (2, 1): 5}
    counts = {(1, 2): 1}
    get_stats([1, 2], counts, 3)
    assert counts == {(1, 2): 4}
