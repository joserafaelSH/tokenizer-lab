//! Regex BPE: merges never cross chunk boundaries. Python: `python/minitok/regex_tokenizer.py`.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
};

use fancy_regex::Regex;

use crate::{
    base::{Pair, add_counts, get_stats, merge},
    basic::BasicTokenizer,
};

/// The same patterns as Python. `r"..."` is a raw string, as in Python.
pub const GPT4_SPLIT_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
pub const GPT2_SPLIT_PATTERN: &str =
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// All the chunks of `text`, in order. The chunks borrow from `text`: nothing is copied.
///
/// `'t` is a lifetime: it says "the returned slices live as long as `text` does".
/// `fancy_regex` can fail while matching, so the answer is a `Result`.
pub fn split_chunks<'t>(pattern: &Regex, text: &'t str) -> fancy_regex::Result<Vec<&'t str>> {
    let mut chunks = Vec::new();
    for m in pattern.find_iter(text) {
        let m = m?;
        if m.start() == m.end() {
            continue; // skip empty matches
        }
        // `m.as_str()` is a slice of `text`, so it has the same lifetime.
        chunks.push(m.as_str());
    }
    Ok(chunks)
}

/// Python makes `RegexTokenizer` inherit from `Tokenizer`; Rust has no
/// inheritance, so it CONTAINS a `BasicTokenizer` and reuses its model.
pub struct RegexTokenizer {
    pattern: Regex,
    /// The merges and vocab. `model.load(..)` reads a saved model.
    pub model: BasicTokenizer,
}

impl RegexTokenizer {
    /// Fails if `pattern` is not a valid regex. It is compiled once, here.
    pub fn new(pattern: &str) -> Result<Self, Box<fancy_regex::Error>> {
        Ok(RegexTokenizer {
            pattern: Regex::new(pattern)?,
            model: BasicTokenizer::new(),
        })
    }

    /// Learn up to `vocab_size - 256` merges from `text`. Python: `train`.
    ///
    /// Three ideas make it fast:
    /// 1. Keep ONE copy of each different chunk, with how often it occurs (its weight).
    /// 2. Keep running pair totals, and fix only the chunks that a merge changes.
    /// 3. Find the best pair with a heap instead of scanning every pair.
    ///
    /// Tie-break: highest count, then smallest pair.
    pub fn train(&mut self, text: &str, vocab_size: usize) -> fancy_regex::Result<()> {
        assert!(
            vocab_size >= 256,
            "vocab_size must be at least 256, got {vocab_size}"
        );
        self.model.reset();

        // How often does each different chunk occur?
        let mut counts: HashMap<&str, i64> = HashMap::new();
        for chunk in split_chunks(&self.pattern, text)? {
            *counts.entry(chunk).or_insert(0) += 1;
        }

        // Each different chunk once, as byte ids, with its weight.
        let mut chunks: Vec<(Vec<u32>, i64)> = counts
            .into_iter()
            .map(|(chunk, weight)| (chunk.bytes().map(u32::from).collect(), weight))
            .collect();

        // Fill the tables. This looks at every chunk, but only once.
        let mut stats: HashMap<Pair, i64> = HashMap::new(); // pair -> total count
        let mut chunks_with: HashMap<Pair, HashSet<usize>> = HashMap::new(); // pair -> which chunks
        for (i, (ids, weight)) in chunks.iter().enumerate() {
            let chunk_stats = get_stats(ids, *weight);
            for &pair in chunk_stats.keys() {
                chunks_with.entry(pair).or_default().insert(i);
            }
            stats = add_counts(stats, chunk_stats);
        }

        // The heap gives out its largest entry first: highest count, and on a tie the
        // smallest pair, because `Reverse` flips the order of the pairs.
        let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = stats
            .iter()
            .map(|(&pair, &count)| (count, Reverse(pair)))
            .collect();

        // One round per merge.
        for _ in 256..vocab_size {
            // PICK: pop until an entry still matches the real count of its pair.
            // Entries that don't are "stale": the count changed after they were pushed.
            let mut found = None;
            while let Some((count, Reverse(pair))) = heap.pop() {
                if stats.get(&pair) == Some(&count) {
                    found = Some(pair);
                    break;
                }
            }
            let Some(best_pair) = found else {
                break; // no pairs left to merge
            };

            // RECORD it as a new token.
            let new_id = self.model.add_merge(best_pair);

            // UPDATE only the chunks that have the pair, and note every pair we touch.
            let mut changed: HashSet<Pair> = HashSet::new();
            for i in chunks_with.remove(&best_pair).unwrap_or_default() {
                let (ids, weight) = &mut chunks[i];

                // 1. Take away what the OLD chunk contributed (negative weight).
                let old_stats = get_stats(ids, -*weight);
                changed.extend(old_stats.keys());
                stats = add_counts(stats, old_stats);

                // 2. Merge the pair inside this chunk.
                *ids = merge(ids, best_pair, new_id);

                // 3. Add what the NEW chunk contributes.
                let new_stats = get_stats(ids, *weight);
                changed.extend(new_stats.keys());
                for &pair in new_stats.keys() {
                    chunks_with.entry(pair).or_default().insert(i);
                }
                stats = add_counts(stats, new_stats);
            }

            // REFRESH the heap, only for the pairs we touched.
            for pair in changed {
                match stats.get(&pair) {
                    // Still exists: push its new count. The old entry is now stale.
                    Some(&count) if count > 0 => heap.push((count, Reverse(pair))),
                    // Gone: remove it from the totals.
                    _ => {
                        stats.remove(&pair);
                    }
                }
            }
        }

        Ok(())
    }

    /// Split into chunks, encode each chunk on its own, and join the ids.
    /// Each different chunk is encoded once per call. Python: `encode_ordinary`.
    pub fn encode_ordinary(&self, text: &str) -> fancy_regex::Result<Vec<u32>> {
        let mut ids: Vec<u32> = Vec::new();
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        for chunk in split_chunks(&self.pattern, text)? {
            let ids_for_chunk = cache
                .entry(chunk)
                .or_insert_with(|| self.model.encode(chunk));
            ids.extend_from_slice(ids_for_chunk);
        }
        Ok(ids)
    }

    /// Same as the basic tokenizer: splitting does not matter when decoding.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.model.decode(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split<'t>(pattern: &str, text: &'t str) -> Vec<&'t str> {
        let regex = Regex::new(pattern).unwrap();
        split_chunks(&regex, text).unwrap()
    }

    #[test]
    fn splits_words_contractions_digits_and_punctuation() {
        assert_eq!(
            split(GPT4_SPLIT_PATTERN, "It's 2026!"),
            vec!["It", "'s", " ", "202", "6", "!"]
        );
    }

    #[test]
    fn gpt2_keeps_the_whole_number() {
        assert_eq!(
            split(GPT2_SPLIT_PATTERN, "It's 2026!"),
            vec!["It", "'s", " 2026", "!"]
        );
    }

    #[test]
    fn the_last_space_joins_the_next_word() {
        assert_eq!(
            split(GPT4_SPLIT_PATTERN, "hello    world"),
            vec!["hello", "   ", " world"]
        );
    }

    #[test]
    fn empty_text_has_no_chunks() {
        assert!(split(GPT4_SPLIT_PATTERN, "").is_empty());
    }

    #[test]
    fn no_text_is_lost() {
        let text = "  Hello,\r\n\r\n  w\u{F6}rld \u{D55C}\u{AD6D}\u{C5B4} \u{1F600} x = 12345;  ";
        for pattern in [GPT4_SPLIT_PATTERN, GPT2_SPLIT_PATTERN] {
            assert_eq!(split(pattern, text).concat(), text);
        }
    }

    // ---- encode per chunk ----

    fn tokenizer() -> RegexTokenizer {
        RegexTokenizer::new(GPT4_SPLIT_PATTERN).unwrap()
    }

    #[test]
    fn untrained_gives_the_bytes() {
        assert_eq!(
            tokenizer().encode_ordinary("a 1").unwrap(),
            vec![97, 32, 49]
        );
        assert!(tokenizer().encode_ordinary("").unwrap().is_empty());
    }

    #[test]
    fn merges_do_not_cross_chunk_boundaries() {
        // "x1" is learned as one token, but the pattern splits letters from digits.
        let mut tokenizer = tokenizer();
        tokenizer.model.train("x1x1x1", 257);
        assert_eq!(tokenizer.model.encode("x1"), vec![256]);
        assert_eq!(tokenizer.encode_ordinary("x1").unwrap(), vec![120, 49]);
    }

    #[test]
    fn matches_python_on_a_sentence() {
        // th, the, " the", at
        let path = std::env::temp_dir().join(format!("minitok-{}-regex.model", std::process::id()));
        std::fs::write(&path, "116 104\n256 101\n32 257\n97 116\n").unwrap();
        let mut tokenizer = tokenizer();
        tokenizer.model.load(&path).unwrap();
        assert_eq!(
            tokenizer.encode_ordinary("the cat sat on the mat").unwrap(),
            vec![
                257, 32, 99, 259, 32, 115, 259, 32, 111, 110, 258, 32, 109, 259
            ]
        );
    }

    #[test]
    fn regex_round_trip() {
        let mut tokenizer = tokenizer();
        tokenizer
            .model
            .train("the cat sat on the mat, the cat sat", 280);
        let text = "The cat's 12345 mats!\r\n  \u{D55C}\u{AD6D}\u{C5B4} \u{1F600}";
        let ids = tokenizer.encode_ordinary(text).unwrap();
        assert_eq!(tokenizer.decode(&ids), text);
    }

    // ---- train on chunks ----
    // The expected merges are what Python's RegexTokenizer learns from the same text.

    fn trained(text: &str, vocab_size: usize) -> RegexTokenizer {
        let mut tokenizer = tokenizer();
        tokenizer.train(text, vocab_size).unwrap();
        tokenizer
    }

    #[test]
    fn learns_the_same_merges_as_python() {
        assert_eq!(
            trained("the cat sat on the mat, the cat sat", 264)
                .model
                .merges,
            vec![
                (97, 116),
                (104, 101),
                (116, 257),
                (32, 99),
                (32, 115),
                (32, 258),
                (259, 256),
                (260, 256),
            ]
        );
    }

    #[test]
    fn a_repeated_chunk_counts_every_time() {
        // Chunks: "111", "222", "222", "222". Without weights, (49, 49) would tie and win.
        assert_eq!(trained("111222222222", 257).model.merges, vec![(50, 50)]);
    }

    #[test]
    fn training_never_merges_across_chunks() {
        // "x", "1", "x", "1", "x", "1": no chunk has two bytes, so there is nothing to learn.
        assert!(trained("x1x1x1", 300).model.merges.is_empty());
    }

    #[test]
    fn training_the_regex_tokenizer_forgets_the_old_model() {
        let mut tokenizer = trained("111222222222", 257);
        tokenizer.train("ab ab", 300).unwrap();
        assert_eq!(tokenizer.model.merges, vec![(97, 98), (32, 256)]);
        assert_eq!(tokenizer.encode_ordinary("ab ab").unwrap(), vec![256, 257]);
    }
}
