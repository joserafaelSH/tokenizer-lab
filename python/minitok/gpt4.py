"""Helpers for loading GPT-4's tokenizer (cl100k_base) from tiktoken."""


import tiktoken

from .regex_tokenizer import GPT4_SPLIT_PATTERN, RegexTokenizer


def bpe(mergeable_ranks: dict[bytes, int], token: bytes, max_rank: int) -> list[bytes]:
    """Split `token` the way BPE built it, using only merges ranked below `max_rank`."""
    parts = [bytes([b]) for b in token]  # start from single bytes
    while True:
        # Find the adjacent pair whose joined bytes have the LOWEST rank.
        best_idx = None
        best_rank = max_rank
        for i in range(len(parts) - 1):
            pair = parts[i] + parts[i + 1]
            if pair in mergeable_ranks and mergeable_ranks[pair] < best_rank:
                best_idx = i
                best_rank = mergeable_ranks[pair]
        if best_idx is None:
            break  # no merge left
        parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    return parts


def recover_merges(mergeable_ranks: dict[bytes, int]) -> dict[tuple[int, int], int]:
    """Rebuild {(left_rank, right_rank): rank} from tiktoken's {bytes: rank}."""
    merges = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue  # single bytes are not merges
        parts = bpe(mergeable_ranks, token, rank)
        assert len(parts) == 2, f"{token!r} did not split into 2 parts"
        merges[(mergeable_ranks[parts[0]], mergeable_ranks[parts[1]])] = rank
    return merges


class GPT4Tokenizer(RegexTokenizer):
    """GPT-4's tokenizer (cl100k_base), rebuilt from tiktoken's table. Not trainable."""

    def __init__(self):
        super().__init__(GPT4_SPLIT_PATTERN)
        enc = tiktoken.get_encoding("cl100k_base")
        ranks = enc._mergeable_ranks

        # Merges and vocab use tiktoken's ids (ranks), not raw byte values.
        self.merges = recover_merges(ranks)
        self.vocab = {rank: token for token, rank in ranks.items() if len(token) == 1}
        for (a, b), new_id in self.merges.items():  # ranks are in order, so a and b exist already
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

        # Byte value -> tiktoken id. For example 97 ("a") -> 64.
        self.byte_shuffle = {b: ranks[bytes([b])] for b in range(256)}

        self.register_special_tokens(enc._special_tokens)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        # Translate raw bytes into GPT-4 ids first. They are all below 256, so they still fit in bytes.
        shuffled = bytes(self.byte_shuffle[b] for b in chunk_bytes)
        return super()._encode_chunk(shuffled)

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        raise NotImplementedError("GPT4Tokenizer is pretrained and cannot be trained.")
