Status: superseded by LR-0006

# Whitespace: leftover spaces form ONE chunk, not one chunk each

Predicting `"x\n    y"`, user got `x`, `\n` and ` y` right but split the three leftover spaces into three chunks. Actual: `['x', '\n', '   ', ' y']`. Misconception: greedy `\s+(?!\S)` backs off exactly one character, so the remaining run stays together. Re-test with a longer run of spaces (interleave) before treating this as learned.
