# Tokenization Resources

## Knowledge

- [Video: "Let's build the GPT Tokenizer" by Andrej Karpathy](https://www.youtube.com/watch?v=zduSFxRajkE)
  The source this repo follows. Use for: BPE, regex splitting, special tokens, GPT-4 parity, LLM quirks.
- [minbpe lecture notes (Karpathy)](https://github.com/karpathy/minbpe/blob/master/lecture.md) (only the intro: char-level, BPE, the "weirdness" list; regex and later parts are in the video)
  Written version of the video, with the "why LLMs are weird" list. Use for: quick citations.
- [minbpe exercise steps (Karpathy)](https://github.com/karpathy/minbpe/blob/master/exercise.md)
  The build order behind ROADMAP.md. Use for: what each phase should achieve.
- [Python docs: Unicode HOWTO](https://docs.python.org/3/howto/unicode.html)
  Official explanation of code points, encodings, `str` vs `bytes`. Use for: Phase 1, lesson 1.
- [RFC 3629: UTF-8](https://www.rfc-editor.org/rfc/rfc3629)
  The UTF-8 specification. Use for: exact byte layout and why invalid sequences exist.
- [Joel Spolsky: The Absolute Minimum Every Software Developer Must Know About Unicode](https://www.joelonsoftware.com/2003/10/08/the-absolute-minimum-every-software-developer-absolutely-positively-must-know-about-unicode-and-character-sets-no-excuses/)
  Readable history and intuition. Use for: why encodings exist.
- [Paper: Sennrich et al., "Neural Machine Translation of Rare Words with Subword Units"](https://arxiv.org/abs/1508.07909)
  Origin of BPE for NLP. Use for: why subwords.
- [tiktoken (OpenAI)](https://github.com/openai/tiktoken)
  Reference implementation of GPT tokenizers. Use for: parity checks, `_mergeable_ranks`.

## Wisdom (Communities)

- None yet. Not asked for; candidates later (Karpathy's video comments, r/LocalLLaMA) when Rust port starts.

## Gaps
- (closed in lesson 13) fancy-regex docs added; parity with Python verified on your data.
- A trusted source on `heapq` lazy deletion (needed for the optimization lessons); Python docs `heapq` page is the likely one.

## Added in lesson 4
- [`regex` on PyPI](https://pypi.org/project/regex/)
  The third-party module `RegexTokenizer` uses for `\p{L}` / `\p{N}` and possessive quantifiers. Use for: pattern syntax.

## Added in lesson 13 (Rust)
- [The Rust Book, ch. 4: Understanding Ownership](https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html)
  Official, free. Use for: why mutating a collection while iterating it is rejected; borrowing vs cloning.
- [std::collections::HashMap](https://doc.rust-lang.org/std/collections/struct.HashMap.html)
  Documents the randomly seeded hasher. Use for: why iteration order must never decide a result.
- [std::collections::BinaryHeap](https://doc.rust-lang.org/std/collections/struct.BinaryHeap.html) and [std::cmp::Reverse](https://doc.rust-lang.org/std/cmp/struct.Reverse.html)
  A max-heap and the min-ordering wrapper. Use for: porting the lazy-deletion heap.
- [fancy-regex](https://docs.rs/fancy-regex/latest/fancy_regex/) ([README](https://github.com/fancy-regex/fancy-regex))
  Backtracking regex with look-around that delegates easy parts to the `regex` crate. Use for: the GPT split pattern.
- [rayon](https://docs.rs/rayon/latest/rayon/) and [maturin](https://github.com/PyO3/maturin)
  Data parallelism; Python bindings. Use for: Phase 9 optimization and Phase 10.
