//! Shared building blocks. Python: `python/minitok/base.py`.

use std::collections::HashMap;

/// Two adjacent token ids. In Python: `tuple[int, int]`.
pub type Pair = (u32, u32);

/// Count adjacent pairs in `ids`; each occurrence adds `weight`. Pure: returns a fresh map.
///
/// Python: `get_stats(ids, counts, weight)` in `python/minitok/base.py`, without the
/// shared `counts` argument. Combine several results with `add_counts`.
pub fn get_stats(ids: &[u32], weight: i64) -> HashMap<Pair, i64> {
    let mut counts = HashMap::new();
    for pair in ids.windows(2).map(|w| (w[0], w[1])) {
        *counts.entry(pair).or_insert(0) += weight;
    }
    counts
}

/// Add every count of `other` into `total` and return it.
/// `total` is moved in and moved back out, so nothing is cloned.
pub fn add_counts(mut total: HashMap<Pair, i64>, other: HashMap<Pair, i64>) -> HashMap<Pair, i64> {
    for (pair, count) in other {
        *total.entry(pair).or_insert(0) += count;
    }
    total
}

/// Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`.
///
/// Python: `merge(ids, pair, new_id)` in `python/minitok/base.py`.
pub fn merge(ids: &[u32], pair: Pair, new_id: u32) -> Vec<u32> {
    let mut merged_ids: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
            merged_ids.push(new_id);
            i += 2; // Skip the next id since we just merged it
        } else {
            merged_ids.push(ids[i]);
            i += 1;
        }
    }
    merged_ids
}

/// Bytes -> ids, applying the earliest-learned merge first (lowest new id).
/// Shared by both tokenizers. Python: `_encode_chunk`.
pub fn encode_bytes(bytes: &[u8], ids_by_pair: &HashMap<Pair, u32>) -> Vec<u32> {
    let mut ids: Vec<u32> = bytes.iter().map(|&b| u32::from(b)).collect();
    loop {
        let stats = get_stats(&ids, 1);
        let Some((new_id, earliest_pair)) = stats
            .keys()
            .filter_map(|&pair| ids_by_pair.get(&pair).map(|&new_id| (new_id, pair)))
            .min()
        else {
            break;
        };
        ids = merge(&ids, earliest_pair, new_id);
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "aaabdaaabac" as bytes: the running example.
    fn example() -> Vec<u32> {
        "aaabdaaabac".bytes().map(u32::from).collect()
    }

    fn stats_of(ids: &[u32], weight: i64) -> HashMap<Pair, i64> {
        get_stats(ids, weight)
    }

    // ---- get_stats ----

    #[test]
    fn counts_the_pairs_of_the_example() {
        let counts = stats_of(&example(), 1);
        println!("counts: {:?}", counts);
        // Same numbers as Python.
        assert_eq!(counts[&(97, 97)], 4);
        assert_eq!(counts[&(97, 98)], 2);
        assert_eq!(counts[&(98, 100)], 1);
        assert_eq!(counts[&(100, 97)], 1);
        assert_eq!(counts[&(98, 97)], 1);
        assert_eq!(counts[&(97, 99)], 1);
        assert_eq!(counts.len(), 6);
    }

    #[test]
    fn weight_multiplies_every_pair() {
        let counts = stats_of(&example(), 3);
        assert_eq!(counts[&(97, 97)], 12);
        assert_eq!(counts[&(97, 99)], 3);
    }

    #[test]
    fn counts_accumulate_across_calls() {
        let counts = add_counts(get_stats(&[1, 2, 3], 1), get_stats(&[1, 2], 5));
        assert_eq!(counts[&(1, 2)], 6);
        assert_eq!(counts[&(2, 3)], 1);
    }

    #[test]
    fn folding_over_weighted_chunks_matches_counting_the_full_text() {
        // Distinct chunks with weights give the same totals as the full list.
        let chunks: Vec<(Vec<u32>, i64)> = vec![
            (vec![97, 97, 98], 1),
            (vec![32, 97, 97, 98], 2),
            (vec![32, 97, 98], 1),
        ];
        let weighted = chunks.iter().fold(HashMap::new(), |total, (ids, w)| {
            add_counts(total, get_stats(ids, *w))
        });

        let mut full = HashMap::new();
        for (ids, w) in &chunks {
            for _ in 0..*w {
                full = add_counts(full, get_stats(ids, 1));
            }
        }
        assert_eq!(weighted, full);
        assert_eq!(weighted[&(97, 97)], 3); // the number from the "aab aab aab ab" example
    }

    #[test]
    fn fewer_than_two_ids_have_no_pairs() {
        assert!(stats_of(&[], 1).is_empty());
        assert!(stats_of(&[7], 1).is_empty());
    }

    // ---- merge ----

    #[test]
    fn merges_the_example_to_the_python_result() {
        // Python: merge(ids, (97, 97), 256) == [256, 97, 98, 100, 256, 97, 98, 97, 99]
        assert_eq!(
            merge(&example(), (97, 97), 256),
            vec![256, 97, 98, 100, 256, 97, 98, 97, 99]
        );
    }

    #[test]
    fn overlapping_pairs_merge_once_from_the_left() {
        // "aaa": the pair is counted twice, but only one replacement is possible.
        assert_eq!(merge(&[97, 97, 97], (97, 97), 256), vec![256, 97]);
        assert_eq!(merge(&[97, 97, 97, 97], (97, 97), 256), vec![256, 256]);
    }

    #[test]
    fn nothing_to_merge_returns_the_same_ids() {
        assert_eq!(merge(&[1, 2, 3], (9, 9), 256), vec![1, 2, 3]);
    }

    #[test]
    fn empty_and_single_inputs_are_fine() {
        assert_eq!(merge(&[], (1, 2), 256), Vec::<u32>::new());
        assert_eq!(merge(&[1], (1, 2), 256), vec![1]);
    }

    #[test]
    fn does_not_change_its_input() {
        let ids = example();
        let _ = merge(&ids, (97, 97), 256);
        assert_eq!(ids, example());
    }
}
