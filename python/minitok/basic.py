from .base import Tokenizer, get_stats, merge


class BasicTokenizer(Tokenizer):
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be at least 256, got {vocab_size}")

        self._reset()

        ids = list(text.encode("utf-8"))

        for i in range(vocab_size - 256):
            stats = get_stats(ids)
            if not stats:
                break  # no more pairs to merge

            most_frequent_pair = max(stats, key=stats.__getitem__)
            new_id = len(self.vocab)
            ids = merge(ids, most_frequent_pair, new_id)
            self.merges[most_frequent_pair] = new_id
            self.vocab[new_id] = self.vocab[most_frequent_pair[0]] + self.vocab[most_frequent_pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{vocab_size - 256}: {most_frequent_pair} -> {new_id} "
                    f"{self.vocab[new_id]!r} ({stats[most_frequent_pair]} occurrences)"
                )

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            stats = get_stats(ids)
            # lowest rank = learned first.
            earliest_pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if earliest_pair not in self.merges:
                break
            new_id = self.merges[earliest_pair]
            ids = merge(ids, earliest_pair, new_id)
        return ids

