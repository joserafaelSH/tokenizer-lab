# Tokenizer Lab

Hands-on study of tokenization, following https://github.com/karpathy/minbpe: a BPE tokenizer written
from scratch in Python (`minitok`), then ported to Rust. See [ROADMAP.md](ROADMAP.md) for progress.

## Layout

| Folder | What is in it |
|---|---|
| `python/` | `minitok` package (character, byte, basic BPE, regex and GPT-4 tokenizers), tests, `train.py`, `bench.py` |
| `rust/` | the Rust port: basic and regex BPE, save/load in the same file format as Python |
| `lessons/`, `reference/` | HTML lessons and glossary (open in a browser) |
| `learning-records/`, `NOTES.md` | what was learned along the way |

## Python

Run from the `python/` folder:

    uv sync                      # create or update the environment
    uv run pytest -v             # run tests
    uv run python train.py       # train on the sample text

## Rust

Run from the `rust/` folder:

    cargo test

Special tokens and GPT-4 parity are not ported yet.

## Python against Rust

Checks that both learn the same merges and produce the same ids, and times them. It needs
`data/tinystories_valid.txt` (the validation file of the TinyStories dataset), which is not in git.
Run from `python/`:

    uv run python compare_rust.py

## Data

`data/kakashi_hatake.txt` is the plain text of the Wikipedia article [Kakashi Hatake](https://en.wikipedia.org/w/index.php?title=Kakashi_Hatake&oldid=1385708717) (revision 1385708717), by Wikipedia contributors, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Other files in `data/` are ignored by git.
