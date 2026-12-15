//! The Rust half of `python/compare_rust.py`. Run that script, not this directly.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use minitok::basic::BasicTokenizer;
use minitok::regex_tokenizer::{GPT4_SPLIT_PATTERN, RegexTokenizer};

fn main() -> std::io::Result<()> {
    let dir = PathBuf::from(std::env::args().nth(1).expect("usage: compare <dir>"));
    let train_text = std::fs::read_to_string(dir.join("train.txt"))?;
    let text = std::fs::read_to_string(dir.join("encode.txt"))?;

    // Speed of training (its merges are thrown away: ties may differ from Python).
    let start = Instant::now();
    let mut trained = BasicTokenizer::new();
    trained.train(&train_text, 512);
    black_box(&trained.merges);
    println!("train {}", start.elapsed().as_secs_f64());

    // Same model as Python, so the ids must be identical.
    let mut tokenizer = BasicTokenizer::new();
    tokenizer.load(&dir.join("python.model"))?;
    let start = Instant::now();
    let ids = tokenizer.encode(&text);
    println!("encode {}", start.elapsed().as_secs_f64());

    assert_eq!(tokenizer.decode(&ids), text, "Rust round trip failed");
    write_ids(&dir.join("rust_ids.txt"), &ids)?;

    // The same merges, applied chunk by chunk.
    let mut regex = RegexTokenizer::new(GPT4_SPLIT_PATTERN).expect("valid pattern");
    regex.model.load(&dir.join("python.model"))?;
    let start = Instant::now();
    let ids = regex.encode_ordinary(&text).expect("regex failed");
    println!("regex {}", start.elapsed().as_secs_f64());
    write_ids(&dir.join("rust_regex_ids.txt"), &ids)?;

    let start = Instant::now();
    regex.train(&train_text, 512).expect("regex failed");
    println!("rtrain {}", start.elapsed().as_secs_f64());
    regex.model.save(&dir.join("rust_regex.model"))?;

    // Many more merges, where the way we pick a pair matters more.
    let start = Instant::now();
    regex.train(&train_text, 4096).expect("regex failed");
    println!("rtrain4k {}", start.elapsed().as_secs_f64());
    regex.model.save(&dir.join("rust_regex_4k.model"))
}

fn write_ids(path: &Path, ids: &[u32]) -> std::io::Result<()> {
    let lines: Vec<String> = ids.iter().map(u32::to_string).collect();
    std::fs::write(path, lines.join("\n"))
}
