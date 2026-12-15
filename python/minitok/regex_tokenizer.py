import heapq
import itertools
from collections import Counter, defaultdict

import regex

from .base import Tokenizer, get_stats, merge

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class RegexTokenizer(Tokenizer):
    def __init__(self, pattern: str = GPT4_SPLIT_PATTERN):
        super().__init__()
        self.pattern = pattern
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be at least 256, got {vocab_size}")

        self._reset()

        # 1. Split the text into chunks and keep ONE copy of each different chunk, with how often it occurs.
        #    ids[i] is the list of byte values of chunk i, and weights[i] is its frequency.
        chunk_counts = Counter(regex.findall(self.pattern, text))
        ids = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        weights = list(chunk_counts.values())

        # 2. Count every pair once, and remember which chunks contain it.
        #    stats[pair] = how many times the pair occurs in the whole text.
        #    where[pair] = indices of the chunks that contain the pair.
        stats: dict[tuple[int, int], int] = {}
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for i, (chunk_ids, weight) in enumerate(zip(ids, weights)):
            get_stats(chunk_ids, stats, weight)
            for pair in set(itertools.pairwise(chunk_ids)):
                where[pair].add(i)

        # 3. A priority queue of pairs. heapq is a MIN-heap, so we store (-count, a, b):
        #    the smallest tuple is the highest count, and on a tie the smallest pair.
        #    Counts change all the time, so entries go stale. Instead of updating them in place,
        #    we push a fresh entry whenever a count changes and skip stale ones when we pop.
        heap = [(-count, a, b) for (a, b), count in stats.items()]
        heapq.heapify(heap)

        for step in range(vocab_size - 256):
            # Pop until we find an entry that still matches the real count of its pair.
            pair = None
            while heap:
                neg_count, a, b = heapq.heappop(heap)
                if stats.get((a, b)) == -neg_count:
                    pair, count = (a, b), -neg_count
                    break
            if pair is None:
                break  # no more pairs to merge
            new_id = len(self.vocab)

            # 4. Only the chunks that contain the pair change. Fix their counts instead of recounting everything.
            changed: set[tuple[int, int]] = set()
            for i in list(where[pair]):
                weight = weights[i]
                old_ids = ids[i]
                for old_pair in itertools.pairwise(old_ids):
                    stats[old_pair] -= weight
                    changed.add(old_pair)
                    if stats[old_pair] == 0:
                        del stats[old_pair]
                for old_pair in set(itertools.pairwise(old_ids)):
                    where[old_pair].discard(i)

                new_ids = merge(old_ids, pair, new_id)
                ids[i] = new_ids
                for new_pair in itertools.pairwise(new_ids):
                    stats[new_pair] = stats.get(new_pair, 0) + weight
                    changed.add(new_pair)
                    where[new_pair].add(i)
            del where[pair]  # the merged pair no longer occurs anywhere

            # Every pair whose count changed gets one fresh entry. Its old entries are now stale.
            for changed_pair in changed:
                if changed_pair in stats:
                    heapq.heappush(heap, (-stats[changed_pair], *changed_pair))

            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(
                    f"merge {step + 1}/{vocab_size - 256}: {pair} -> {new_id} "
                    f"{self.vocab[new_id]!r} ({count} occurrences)"
                )

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        # same loop as BasicTokenizer.encode, starting from list(chunk_bytes)
        ids = list(chunk_bytes)
        while len(ids) > 1:
            stats = get_stats(ids)
            # lowest rank = learned first.
            earliest_pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if earliest_pair not in self.merges:
                break
            new_id = self.merges[earliest_pair]
            ids = merge(ids, earliest_pair, new_id)
        return ids
    
    def register_special_tokens(self, special_tokens: dict[str, int]) -> None:
        """Register strings like "<|endoftext|>" that always map to a single id."""
        self.special_tokens = dict(special_tokens)
        self.inverse_special_tokens = {token_id: token for token, token_id in special_tokens.items()}

    def decode(self, ids: list[int]) -> str:
        parts = []
        for token_id in ids:
            if token_id in self.vocab:
                parts.append(self.vocab[token_id])
            elif token_id in self.inverse_special_tokens:
                parts.append(self.inverse_special_tokens[token_id].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {token_id}")
        return b"".join(parts).decode("utf-8", errors="replace")

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as plain text."""
        # The same chunk (" the", ",", ...) appears many times, so encode each different chunk only once.
        # The cache lives for this call only, so it can never go stale after train() or load().
        cache: dict[str, list[int]] = {}
        ids: list[int] = []
        for chunk in regex.findall(self.pattern, text):
            chunk_ids = cache.get(chunk)
            if chunk_ids is None:
                chunk_ids = cache[chunk] = self._encode_chunk(chunk.encode("utf-8"))
            ids.extend(chunk_ids)
        return ids

    def encode(self, text: str, allowed_special="none_raise") -> list[int]:
        """Encode text. `allowed_special` is "all", "none", "none_raise" or a set of strings."""
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            for token in self.special_tokens:
                if token in text:
                    raise ValueError(f"text contains the special token {token!r}; pass allowed_special")
        elif isinstance(allowed_special, set):
            special = {token: i for token, i in self.special_tokens.items() if token in allowed_special}
        else:
            raise ValueError(f"allowed_special={allowed_special!r} not understood")

        if not special:
            return self.encode_ordinary(text)

        # Split on the special tokens, keeping them. Longest first, so a token wins over its own prefix.
        names = sorted(special, key=len, reverse=True)
        pattern = "(" + "|".join(regex.escape(name) for name in names) + ")"
        ids: list[int] = []
        for part in regex.split(pattern, text):
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids
