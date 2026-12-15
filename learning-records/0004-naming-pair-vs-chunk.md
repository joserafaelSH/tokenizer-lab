# Renamed the misleading encode variable, needed a nudge on naming

User first chose `encode_chunk` (verb, wrong concept, collides with `_encode_chunk` method), then `earliest_pair`. Shows understanding that encode picks the lowest rank, not the most frequent. Tests passing does not verify naming; keep tying "does the name say what it is" to chunk vs pair vocabulary.
