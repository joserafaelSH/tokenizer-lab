//! Basic BPE: merges are learned over the whole text. Python: `python/minitok/basic.py`.

use crate::base::Pair;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, prelude::*};
use std::path::Path;

pub struct BasicTokenizer {
    /// In the order learned: `merges[i]` creates the id `256 + i`. This is the saved model.
    pub merges: Vec<Pair>,
    /// Lookup: pair -> the id it becomes (Python's `self.merges` dict).
    pub(crate) ids_by_pair: HashMap<Pair, u32>,
    /// `vocab[id]` = the bytes of that token (Python's `self.vocab`).
    vocab: Vec<Vec<u8>>,
}

impl BasicTokenizer {
    /// An untrained tokenizer: 256 byte tokens, no merges. Python: `_reset`.
    pub fn new() -> Self {
        BasicTokenizer {
            merges: Vec::new(),
            ids_by_pair: HashMap::new(),
            vocab: (0..=255u8).map(|b| vec![b]).collect(),
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new()
    }

    /// Record the next merge and return its new id. Both ids of `pair` must already exist.
    pub(crate) fn add_merge(&mut self, pair: Pair) -> u32 {
        let new_id = self.vocab.len() as u32;
        let mut bytes = self.vocab[pair.0 as usize].clone();
        bytes.extend_from_slice(&self.vocab[pair.1 as usize]);
        self.vocab.push(bytes);
        self.merges.push(pair);
        self.ids_by_pair.insert(pair, new_id);
        new_id
    }

    /// Learn up to `vocab_size - 256` merges from `text`, forgetting any earlier training.
    ///
    /// Tie-break: among pairs with the same count, take the SMALLEST pair.
    /// (A `HashMap` has no stable order, so "first seen" is not available.)
    pub fn train(&mut self, text: &str, vocab_size: usize) {
        assert!(
            vocab_size >= 256,
            "vocab_size must be at least 256, got {vocab_size}"
        );
        self.reset();
        let mut ids: Vec<u32> = text.bytes().map(u32::from).collect();
        for _ in 256..vocab_size {
            let counts = crate::base::get_stats(&ids, 1);

            // Find the pair with the highest count, tie-breaking by smallest pair.
            let Some((&best_pair, _)) = counts
                .iter()
                .max_by_key(|&(pair, count)| (count, Reverse(pair)))
            else {
                break; // No more pairs to merge
            };
            let new_id = self.add_merge(best_pair);
            ids = crate::base::merge(&ids, best_pair, new_id);
        }
    }

    /// Text -> ids, applying the earliest-learned merge first.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        crate::base::encode_bytes(text.as_bytes(), &self.ids_by_pair)
    }

    /// Write the merges, one `a b` line each, in the order learned (same file as Python).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut file = File::create(path)?;
        for &(a, b) in &self.merges {
            writeln!(file, "{a} {b}")?;
        }
        let mut vocab_file = File::create(path.with_extension("vocab"))?;
        for (i, _) in self.merges.iter().enumerate() {
            let id = 256 + i;
            let bytes = &self.vocab[id];
            writeln!(vocab_file, "{id} {:?}", String::from_utf8_lossy(bytes))?;
        }
        Ok(())
    }

    /// Replace this model with the one in `path`, rebuilding `ids_by_pair` and `vocab`.
    /// A bad line is an error of kind `io::ErrorKind::InvalidData`, not a panic.
    pub fn load(&mut self, path: &Path) -> io::Result<()> {
        self.reset();
        let file = File::open(path)?;
        let reader = io::BufReader::new(file);
        for line in reader.lines() {
            let line = line?;

            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Invalid line: {}", line),
                ));
            }
            let a: u32 = parts[0].parse().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Invalid number: {}", parts[0]),
                )
            })?;
            let b: u32 = parts[1].parse().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Invalid number: {}", parts[1]),
                )
            })?;
            let size = self.vocab.len();
            if a as usize >= size || b as usize >= size {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Invalid ID: {}", line),
                ));
            }
            self.add_merge((a, b));
        }
        Ok(())
    }

    /// Ids -> text. Join ALL the bytes first, then decode once.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.vocab[id as usize]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl Default for BasicTokenizer {
    fn default() -> Self {
        Self::new()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = "aaabdaaabac";

    fn trained(text: &str, vocab_size: usize) -> BasicTokenizer {
        let mut tokenizer = BasicTokenizer::new();
        tokenizer.train(text, vocab_size);
        tokenizer
    }

    // ---- save and load ----

    /// A file path in the system temp folder, different for each test.
    fn temp_model(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("minitok-{}-{name}.model", std::process::id()))
    }

    #[test]
    fn save_writes_one_merge_per_line() {
        let path = temp_model("save");
        trained(EXAMPLE, 259).save(&path).unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "97 97\n97 98\n256 257\n"
        );
    }

    #[test]
    fn loads_a_model_saved_by_python() {
        // Python's BasicTokenizer breaks the tie differently; Windows adds \r\n.
        let path = temp_model("python");
        std::fs::write(&path, "97 97\r\n256 97\r\n257 98\r\n").unwrap();
        let mut tokenizer = trained("xyxy", 258);
        tokenizer.load(&path).unwrap();
        assert_eq!(tokenizer.merges, vec![(97, 97), (256, 97), (257, 98)]);
        assert_eq!(tokenizer.encode(EXAMPLE), vec![258, 100, 258, 97, 99]);
        assert_eq!(tokenizer.decode(&[258]), "aaab");
    }

    #[test]
    fn load_rejects_bad_lines() {
        // Not numbers, one number, three numbers, and an id that does not exist yet.
        for (i, bad) in ["a b\n", "97\n", "97 98 99\n", "97 300\n"]
            .iter()
            .enumerate()
        {
            let path = temp_model(&format!("bad{i}"));
            std::fs::write(&path, bad).unwrap();
            let error = BasicTokenizer::new().load(&path).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "input: {bad:?}");
        }
    }

    // ---- decode (works without training) ----

    #[test]
    fn decodes_raw_bytes() {
        assert_eq!(BasicTokenizer::new().decode(&[104, 105]), "hi");
    }

    #[test]
    fn decodes_a_character_split_over_several_ids() {
        // The 3 UTF-8 bytes of one Korean character.
        assert_eq!(BasicTokenizer::new().decode(&[237, 149, 156]), "\u{D55C}");
    }

    #[test]
    fn invalid_bytes_become_the_replacement_character() {
        assert_eq!(BasicTokenizer::new().decode(&[128]), "\u{FFFD}");
    }

    // ---- train ----

    #[test]
    fn learns_the_merges_of_the_example() {
        // Second merge is a tie: (97, 98) and (256, 97) both appear twice.
        // Smallest pair wins here. Python's BasicTokenizer takes (256, 97) instead.
        assert_eq!(
            trained(EXAMPLE, 259).merges,
            vec![(97, 97), (97, 98), (256, 257)]
        );
    }

    #[test]
    fn stops_when_there_are_no_pairs_left() {
        assert_eq!(trained("ab", 300).merges, vec![(97, 98)]);
    }

    #[test]
    fn training_again_forgets_the_old_model() {
        let mut tokenizer = trained(EXAMPLE, 259);
        tokenizer.train("xy", 257);
        assert_eq!(tokenizer.merges, vec![(120, 121)]);
        assert_eq!(tokenizer.decode(&[256]), "xy");
    }

    // ---- encode ----

    #[test]
    fn encodes_the_example() {
        assert_eq!(
            trained(EXAMPLE, 259).encode(EXAMPLE),
            vec![258, 100, 258, 97, 99]
        );
    }

    #[test]
    fn encodes_empty_and_single_byte_text() {
        let tokenizer = trained(EXAMPLE, 259);
        assert_eq!(tokenizer.encode(""), Vec::<u32>::new());
        assert_eq!(tokenizer.encode("a"), vec![97]);
    }

    #[test]
    fn round_trips_text_it_never_saw() {
        let tokenizer = trained(EXAMPLE, 259);
        let text = "hello aaab \u{D55C}\u{AD6D}\u{C5B4} \u{1F600}";
        let encoded = tokenizer.encode(text);
        let decoded = tokenizer.decode(&encoded);
        println!("Text: {}", text);
        println!("Encoded: {:?}", encoded);

        println!("Decoded: {}", decoded);
        assert_eq!(decoded, text);
    }
}
