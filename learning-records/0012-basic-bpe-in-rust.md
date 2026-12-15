# Wrote basic BPE in Rust (train, encode, decode)

The user implemented all three in `rust/src/basic.rs` against provided tests (19 pass), then
applied review fixes: replaced a linear scan of `merges` with an `ids_by_pair` lookup, and used
the id returned by `min()`. Used `Reverse` for the tie-break and `let ... else` without help
beyond hints.

Needed `ids_by_pair` explained after using it (why a `Vec` and a `HashMap` for one model).
Explained correctly why `encode` takes `&self` and `train` takes `&mut self`.


Save/load done too (22 tests pass), with `Result` and `?`. Needed the bounds check in `load`
explained with a concrete "numbered boxes" example (bad id panics unless checked first).
Next: cross-check Python and Rust on the same model file, then regex tokenizer.

Regex tokenizer parts 1-3 done in Rust (31 tests pass): `split_chunks` with a lifetime, composition
instead of inheritance, per-call chunk cache with the `entry` API. Simplified `encode_ordinary` to
call `model.encode(chunk)` without prompting. Measured on 100 KB: 0.239s whole text, 0.015s per
chunk, 0.009s cached. Next: train on chunks (simple first, then incremental counts and heap).

Chunk training done in Rust (35 tests pass, same merges as Python). Recount version: 0.180s on
200 KB; with `stats` + `chunks_with`: 0.020s (Python with heap: 0.063s). Needed the weight and the
update loop explained step by step with a small trace; a fill-once / learn loop split made it click.
Next: heap with lazy deletion.
