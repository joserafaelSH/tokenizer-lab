"""A slow, obviously-correct BPE trainer. Faster trainers must produce the same merges."""

import regex

from minitok.base import get_stats, merge


def naive_train(text: str, vocab_size: int, pattern: str) -> dict[tuple[int, int], int]:
    ids = [list(chunk.encode("utf-8")) for chunk in regex.findall(pattern, text)]  # one list per occurrence
    merges: dict[tuple[int, int], int] = {}
    for new_id in range(256, vocab_size):
        stats: dict[tuple[int, int], int] = {}
        for chunk_ids in ids:
            get_stats(chunk_ids, stats)
        if not stats:
            break
        pair = max(stats, key=lambda p: (stats[p], -p[0], -p[1]))  # highest count; ties -> smallest pair
        ids = [merge(chunk_ids, pair, new_id) for chunk_ids in ids]
        merges[pair] = new_id
    return merges
