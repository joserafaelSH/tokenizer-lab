# Teaching notes (for the teacher; the user's own study notes live in NOTES.md, do not overwrite)

- User wants 100% understanding of the repo, ability to explain to others, Python idioms, optimizations, and a non-copy-paste Rust port.
- Ground lessons in the user's own files (`python/minitok/*`) and use real outputs from running them.
- On Windows the console is cp1252: set `PYTHONIOENCODING=utf-8` to print Korean/emoji.
- Suggested path: 1 bytes/UTF-8 -> 2 BPE train/encode -> 3 regex split -> 4 special tokens -> 5 GPT-4 parity -> 6 fast training (several lessons) -> 7 LLM quirks -> 8 Rust design.
