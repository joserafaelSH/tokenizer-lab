# Tokenizer Lab

A BPE (byte pair encoding) tokenizer built from scratch to understand how large language models read
text: first in Python, then ported to Rust. It follows the path of
[minbpe](https://github.com/karpathy/minbpe) by Andrej Karpathy.

The package is called `minitok`.

## What is implemented

| Feature | Python | Rust |
|---|:---:|:---:|
| Character and byte tokenizers | yes | |
| Basic BPE: train, encode, decode | yes | yes |
| Regex pre-splitting (GPT-2 and GPT-4 patterns) | yes | yes |
| Save and load, same `.model` file format | yes | yes |
| Fast training: distinct chunks, incremental counts, heap | yes | yes |
| Encode cache for repeated chunks | yes | yes |
| Special tokens | yes | not yet |
| GPT-4 (`cl100k_base`) parity | yes | not yet |

## How it works

BPE starts with 256 tokens, one per byte, and repeatedly replaces the most frequent adjacent pair
with a new token.

```
"aaabdaaabac"      merge "aa" -> Z
"ZabdZabac"        merge "ab" -> Y      (tied with "Za")
"ZYdZYac"          merge "ZY" -> X
"XdXac"
```

The model is just the ordered list of merges. Encoding applies them to new text, earliest first, and
decoding joins the bytes of every token and reads them as UTF-8.

The regex tokenizer first cuts text into chunks (words, numbers, punctuation), so a token never
crosses a chunk boundary:

```
"It's 2026!"  ->  ["It", "'s", " ", "202", "6", "!"]
```

## Python

You need [uv](https://docs.astral.sh/uv/). Run from the `python/` folder.

```bash
uv sync                      # create the environment
uv run pytest                # run the tests
uv run python train.py       # train on the sample text, saves models/basic.model
uv run python bench.py       # training time, encode speed, compression
```

Train your own tokenizer:

```python
from minitok.regex_tokenizer import RegexTokenizer

text = open("../data/kakashi_hatake.txt", encoding="utf-8").read()

tokenizer = RegexTokenizer()
tokenizer.train(text, vocab_size=512)

ids = tokenizer.encode("Kakashi is a ninja.")
assert tokenizer.decode(ids) == "Kakashi is a ninja."
```

Use GPT-4's tokenizer, rebuilt from the table that `tiktoken` provides (downloaded on first use):

```python
from minitok.gpt4 import GPT4Tokenizer

gpt4 = GPT4Tokenizer()
print(gpt4.encode("hello world!!!?"))
print(gpt4.encode("<|endoftext|>", allowed_special="all"))
```

## Rust

Run from the `rust/` folder.

```bash
cargo test
```

```rust
use std::path::Path;

use minitok::regex_tokenizer::{GPT4_SPLIT_PATTERN, RegexTokenizer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string("../data/kakashi_hatake.txt")?;

    let mut tokenizer = RegexTokenizer::new(GPT4_SPLIT_PATTERN)?;
    tokenizer.train(&text, 512)?;

    let ids = tokenizer.encode_ordinary("Kakashi is a ninja.")?;
    assert_eq!(tokenizer.decode(&ids), "Kakashi is a ninja.");

    tokenizer.model.save(Path::new("kakashi.model"))?; // Python can load this file
    Ok(())
}
```

## Python against Rust

`compare_rust.py` checks that both languages learn the same merges and produce the same ids, then
times them. It needs `data/tinystories_valid.txt`, the validation file of the
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset, which is not in git.

```bash
cd python
uv run python compare_rust.py
```

One run on Windows 11, training on 200,000 characters and encoding 100,000 others:

| Task | Python | Rust (`--release`) |
|---|---:|---:|
| Basic BPE, train (vocab 512) | 7.04 s | 0.52 s |
| Basic BPE, encode | 3.66 s | 0.31 s |
| Regex BPE, train (vocab 512) | 0.070 s | 0.020 s |
| Regex BPE, train (vocab 4096) | 0.098 s | 0.030 s |
| Regex BPE, encode | 0.029 s | 0.007 s |

The basic and regex rows are different tokenizers. The gap between them shows how much the algorithm
matters: the regex version is far faster in either language. These are single timings, so treat them
as approximate.

Always time Rust with `--release`. In a debug build it was barely faster than Python here.

## What made training fast

1. **Count each different chunk once**, multiplied by how often it appears.
2. **Update counts incrementally:** after a merge, only the chunks that contain the pair change.
3. **Keep the pairs in a heap.** Outdated entries are skipped when they come out.

Ties go to the smallest pair, so training gives the same result every time and in both languages.
The one exception is Python's `BasicTokenizer`, kept simple, which takes the first pair it saw.

## Layout

| Folder | Contents |
|---|---|
| `python/minitok/` | the Python tokenizers |
| `python/tests/` | tests, including a slow reference trainer to check the fast one against |
| `rust/src/` | `base.rs` (shared pieces), `basic.rs`, `regex_tokenizer.rs` |
| `lessons/`, `reference/` | interactive HTML lessons and a glossary: clone and open in a browser |
| `learning-records/`, `NOTES.md` | what was learned along the way |
| `ROADMAP.md` | the plan and what is left |

## Data

`data/kakashi_hatake.txt` is the plain text of the Wikipedia article [Kakashi Hatake](https://en.wikipedia.org/w/index.php?title=Kakashi_Hatake&oldid=1385708717) (revision 1385708717), by Wikipedia contributors, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Other files in `data/` are ignored by git.
