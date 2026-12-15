# Predicts whitespace chunking correctly

After correction, user predicted `"a" + 5 spaces + "b"` as `a`, four spaces, ` b` (correct): the last space joins the next word and the rest stay one chunk. Supersedes LR-0005. Floor: can split text with the GPT-4 pattern by hand for letters, digits, punctuation and whitespace.
