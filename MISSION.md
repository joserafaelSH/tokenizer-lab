# Mission: Tokenization, by understanding `tokenizer-lab` completely

## Why
Understand every line of this repo (minitok: byte BPE, regex splitting, GPT-4 parity, special tokens, fast training) well enough to teach it, to explain LLM token quirks, and to port it to Rust by redesigning it, not translating it line by line.

## Success looks like
- Explain to someone else, without notes, how text becomes bytes, bytes become BPE tokens, and why GPT-4 splits with a regex first.
- Predict LLM oddities (spelling, digits, whitespace, non-English cost, `<|endoftext|>`) from how the text tokenizes.
- Explain each Python idiom used in the repo (`itertools.pairwise`, `heapq`, `defaultdict`, `Counter`, dataclass-free typing) and why.
- Explain each Phase 8 optimization: unique chunks with counts, incremental pair counts, `where` index, lazy-deletion heap, encode cache, tie-break rule, and what each one buys.
- Sketch the Rust design (types, ownership, data structures, `fancy-regex`) and justify where it should differ from the Python.

## Constraints
- Learns on top of code already written by the user (phases 0-4, 6-8 done). Lessons should point at their own files.
- Python 3.12 / `uv`, Windows. Rust not started.

## Out of scope
- Neural network internals, attention, training an LLM.
- SentencePiece / Llama, Hugging Face `tokenizers` (until the core is solid).
