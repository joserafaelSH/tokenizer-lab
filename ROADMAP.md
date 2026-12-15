# Tokenizer Lab: Roadmap

Goal: understand tokenization by building it. Simple tokenizer -> BPE in Python -> GPT-4 parity -> fast Python -> Rust.

References:
- Repo: https://github.com/karpathy/minbpe
- Exercise steps: https://github.com/karpathy/minbpe/blob/master/exercise.md
- Lecture notes: https://github.com/karpathy/minbpe/blob/master/lecture.md
- Video: https://www.youtube.com/watch?v=zduSFxRajkE

## Rules of the game
1. Write the code yourself first. Open the minbpe source only after your version works or you are truly stuck.
2. Every phase ends with passing tests and a commit.
3. Write what surprised you in `NOTES.md`.

## Planned layout (create folders as you reach them)

    tokenizer-lab/
      ROADMAP.md
      NOTES.md
      data/          training texts
      python/        tokenizer package, tests, train.py
      rust/          cargo project (phase 9)
      models/        saved .model / .vocab files

---

## Phase 0: Setup
- [x] `git init`, add `.gitignore` (venv, `target/`, `models/`, large data)
- [x] Python environment with `uv`; add `regex`, `tiktoken`, `pytest`
- [x] Get a training text (`data/kakashi_hatake.txt`)

**Done when:** `pytest` runs and `import regex, tiktoken` works.

## Phase 1: Text, Unicode, bytes
- [ ] Explore `ord()`, `chr()`, `str.encode("utf-8")`, `bytes.decode(..., errors="replace")`
- [ ] Compare UTF-8, UTF-16 and UTF-32 lengths for English, Portuguese, Korean and emoji

**Answer in NOTES.md:** Why not use code points as tokens? Why UTF-8? Why can decoding a single token fail?

## Phase 2: The simplest tokenizer
- [x] `CharTokenizer`: vocabulary built from the characters of a text, with `train`, `encode`, `decode`
- [x] `ByteTokenizer`: vocabulary of 256, nothing to train

**Done when:** `decode(encode(s)) == s`. For `CharTokenizer`, decide what happens with an unseen character.

## Phase 3: BPE (minbpe exercise step 1)
- [x] `get_stats(ids)`: count adjacent pairs
- [x] `merge(ids, pair, new_id)`: replace a pair
- [x] `BasicTokenizer.train(text, vocab_size, verbose=False)`
- [x] `decode(ids)`
- [x] `encode(text)`: apply merges in the order they were learned

**Done when:**
- Training on `"aaabdaaabac"` with `vocab_size=256+3` encodes it to `[258, 100, 258, 97, 99]`
- Round trip works on empty string, one character, emoji and the whole training file

## Phase 4: Make it a real library
- [x] `Tokenizer` base class with shared helpers
- [x] `save` / `load` (`.model` to load, `.vocab` to read by eye)
- [x] `train.py` script
- [x] Print the learned merges and look at them

**Done when:** a loaded model encodes exactly like the one that was saved.

## Phase 5: Regex splitting (step 2)
- [x] `RegexTokenizer`: split into chunks, count and merge pairs inside chunks only
- [x] Start with the GPT-2 pattern, then the GPT-4 pattern; explain each alternative in NOTES.md
- [x] Compare merges and compression ratio against `BasicTokenizer`

GPT-4 split pattern:

    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

**Done when:** no token mixes letters with digits.

## Phase 6: Match GPT-4 (step 3)
- [x] Load `cl100k_base` from tiktoken
- [x] Recover pair merges from `_mergeable_ranks` (try it yourself, then compare with `recover_merges` in `minbpe/gpt4.py`)
- [x] Handle the byte shuffle in both `encode` and `decode`

**Done when:** ids equal tiktoken's for `"hello world!!!? (안녕하세요!) lol123 😉"` and for a larger file.

## Phase 7: Special tokens (step 4)
- [x] `register_special_tokens`
- [x] `encode(text, allowed_special=...)` with `"all"`, `"none"`, `"none_raise"` or a set
- [x] `encode_ordinary`

**Done when:** `"<|endoftext|>hello world"` with `allowed_special="all"` gives `[100257, 15339, 1917]`.

## Phase 8: Train bigger and make Python fast
- [x] Benchmark script: training time, encode MB/s, tokens per byte
- [x] Profile (`cProfile`) before changing anything
- [x] Train on larger data (for example TinyStories, 10-100 MB) with bigger vocabularies
- [x] Train on unique chunks with their counts instead of the full text
- [x] Update pair counts incrementally instead of recounting everything
- [x] Keep a priority queue of best pairs
- [x] Cache encoded chunks
- [ ] Optional: `multiprocessing`
- [x] Fix an explicit tie-break rule for equal counts (for example: smallest pair wins)

**Done when:** the fast version produces the same merges as a slow reference using the same tie-break rule, and the speedup is recorded.

## Phase 9: Rewrite in Rust
Port in the same order, testing against Python at each step.
- [x] `get_stats` and `merge`
- [x] Basic BPE: train, encode, decode (`Vec<u8>`, `HashMap<(u32, u32), u32>`)
- [x] Save / load in the same file format as Python
- [x] Regex splitting. The `regex` crate has no lookahead, which the GPT patterns need; try `fancy-regex` and verify its chunks match Python's
- [ ] Special tokens and GPT-4 parity
- [x] Unit tests, plus differential tests: same input -> same merges and ids as Python
- [ ] Optimize: incremental counts, `BinaryHeap`, `rayon`; measure with `criterion` in `--release`

Watch out: Rust's `HashMap` iteration order is random, so without the tie-break rule from phase 8 the merges will differ between runs.

**Done when:** identical output to Python and a benchmark table comparing both (and tiktoken for encoding).

## Phase 10: Stretch goals
- [ ] Python bindings with PyO3 + maturin
- [ ] CLI: `train`, `encode`, `decode`
- [ ] SentencePiece-style BPE on code points (exercise step 5, Llama)
- [ ] Compare with Hugging Face `tokenizers`
- [ ] Compare with https://github.com/gnp/minbpe-rs, only after finishing your own
