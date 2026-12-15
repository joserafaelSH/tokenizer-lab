"""Benchmark: how fast is training and encoding, and how well does it compress?

Run from the python/ folder:
    uv run python bench.py                         # default text, vocab_size 512
    uv run python bench.py --vocab-size 1024
    uv run python bench.py path/to/text.txt
    uv run python bench.py --profile               # also show where the time goes
"""

import argparse
import cProfile
import pstats
import time
from pathlib import Path

from minitok.regex_tokenizer import RegexTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEXT = ROOT / "data" / "kakashi_hatake.txt"


def timed(func, *args):
    """Run func(*args) and return (result, seconds)."""
    start = time.perf_counter()
    result = func(*args)
    return result, time.perf_counter() - start


def run(text: str, vocab_size: int) -> None:
    n_bytes = len(text.encode("utf-8"))
    tok = RegexTokenizer()

    _, train_seconds = timed(tok.train, text, vocab_size)
    ids, encode_seconds = timed(tok.encode_ordinary, text)
    decoded, decode_seconds = timed(tok.decode, ids)
    assert decoded == text, "round trip failed!"

    mb = n_bytes / 1e6
    print(f"text           {n_bytes:>12,} bytes   vocab_size {vocab_size}")
    print(f"train          {train_seconds:>12.2f} s     {mb / train_seconds:>8.3f} MB/s")
    print(f"encode         {encode_seconds:>12.3f} s     {mb / encode_seconds:>8.3f} MB/s")
    print(f"decode         {decode_seconds:>12.4f} s")
    print(f"tokens         {len(ids):>12,}")
    print(f"compression    {n_bytes / len(ids):>12.2f} bytes per token")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--profile", action="store_true", help="show the slowest functions")
    args = parser.parse_args()

    text = args.path.read_text(encoding="utf-8")

    if args.profile:
        profiler = cProfile.Profile()
        profiler.runcall(run, text, args.vocab_size)
        print("\nslowest functions (sorted by time spent inside the function itself):")
        pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(8)
    else:
        run(text, args.vocab_size)


if __name__ == "__main__":
    main()
