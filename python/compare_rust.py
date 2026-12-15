"""Differential test and timing: Python BasicTokenizer against the Rust one.

Run from `python/`:  .venv/Scripts/python compare_rust.py
Add --debug to see how slow an unoptimized Rust build is.
"""

import subprocess
import sys
import time
from pathlib import Path

from minitok.basic import BasicTokenizer
from minitok.regex_tokenizer import RegexTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rust" / "target" / "compare"  # ignored by git

TRAIN_CHARS = 200_000
ENCODE_CHARS = 100_000
VOCAB_SIZE = 512


def main() -> None:
    with open(ROOT / "data" / "tinystories_valid.txt", encoding="utf-8") as f:
        train_text = f.read(TRAIN_CHARS)
        text = f.read(ENCODE_CHARS)  # text the model did not train on

    OUT.mkdir(parents=True, exist_ok=True)
    # Written as bytes, so Windows does not change the newlines and both sides read the same.
    (OUT / "train.txt").write_bytes(train_text.encode("utf-8"))
    (OUT / "encode.txt").write_bytes(text.encode("utf-8"))

    tokenizer = BasicTokenizer()
    start = time.perf_counter()
    tokenizer.train(train_text, VOCAB_SIZE)
    py_train = time.perf_counter() - start
    tokenizer.save(str(OUT / "python.model"))

    start = time.perf_counter()
    ids = tokenizer.encode(text)
    py_encode = time.perf_counter() - start

    regex_tokenizer = RegexTokenizer()
    regex_tokenizer.load(str(OUT / "python.model"))
    start = time.perf_counter()
    regex_ids = regex_tokenizer.encode_ordinary(text)
    py_regex = time.perf_counter() - start

    regex_trainer = RegexTokenizer()
    start = time.perf_counter()
    regex_trainer.train(train_text, VOCAB_SIZE)
    py_rtrain = time.perf_counter() - start
    regex_trainer.save(str(OUT / "python_regex.model"))

    start = time.perf_counter()
    regex_trainer.train(train_text, 4096)
    py_rtrain4k = time.perf_counter() - start
    regex_trainer.save(str(OUT / "python_regex_4k.model"))

    profile = [] if "--debug" in sys.argv else ["--release"]
    run = subprocess.run(
        ["cargo", "run", "--quiet", *profile, "--example", "compare", "--", str(OUT)],
        cwd=ROOT / "rust",
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        sys.exit(run.stderr)
    rust = {name: float(seconds) for name, seconds in map(str.split, run.stdout.splitlines())}
    rust_ids = [int(line) for line in (OUT / "rust_ids.txt").read_text().split()]
    rust_regex_ids = [int(line) for line in (OUT / "rust_regex_ids.txt").read_text().split()]

    build = "debug" if "--debug" in sys.argv else "release"
    print(f"{len(text.encode('utf-8'))} bytes -> {len(ids)} ids")
    print(f"same ids: basic {ids == rust_ids}, regex {regex_ids == rust_regex_ids}")
    same_model = (OUT / "python_regex.model").read_text() == (OUT / "rust_regex.model").read_text()
    print(f"same regex-trained merges: {same_model}")
    same_4k = (OUT / "python_regex_4k.model").read_text() == (OUT / "rust_regex_4k.model").read_text()
    print(f"same merges at vocab 4096: {same_4k}")
    print(f"{'':8}{'Python':>10}{'Rust ' + build:>15}{'speedup':>10}")
    for name, py in (("train", py_train), ("encode", py_encode), ("regex", py_regex), ("rtrain", py_rtrain), ("rtrain4k", py_rtrain4k)):
        print(f"{name:8}{py:9.3f}s{rust[name]:14.3f}s{py / rust[name]:9.1f}x")


if __name__ == "__main__":
    main()
