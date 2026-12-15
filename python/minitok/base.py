import itertools
from pathlib import Path


def get_stats(
    ids: list[int],
    counts: dict[tuple[int, int], int] | None = None,
    weight: int = 1,
) -> dict[tuple[int, int], int]:
    """Count adjacent pairs in ids. Each occurrence adds `weight` (use it for a chunk that appears many times)."""
    if counts is None:
        counts = {}
    for a, b in itertools.pairwise(ids):
        counts[(a, b)] = counts.get((a, b), 0) + weight
    return counts


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    a, b = pair
    merged_ids : list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
            merged_ids.append(new_id)
            i += 2  # skip the next id since it's part of the pair
        else:
            merged_ids.append(ids[i])
            i += 1
    return merged_ids

class Tokenizer:
    def __init__(self):
        self._reset()

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def _reset(self) -> None:
        self.merges : dict[tuple[int, int], int] = {}                                  # (id, id) -> new id
        self.vocab : dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def load(self, path: str)-> None:
        self._reset()
        with open(path, encoding="utf-8") as f:
            for line in f:
                a, b = map(int, line.split())
                new_id = len(self.vocab)
                self.merges[(a, b)] = new_id
                self.vocab[new_id] = self.vocab[a] + self.vocab[b]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"{a} {b}\n" for (a, b) in self.merges)

        vocab_path = Path(path).with_suffix(".vocab")
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.writelines(f"{new_id} {self._render(self.vocab[new_id])}\n" for (a, b), new_id in self.merges.items())

    def decode(self, ids: list[int]) -> str:
        vocab_bytes = b''.join(self.vocab[i] for i in ids)
        return vocab_bytes.decode("utf-8", errors="replace")

    def _render(self, token: bytes) -> str:
        return repr(token.decode("utf-8", errors="replace"))