# Notes

## Phase 1: Text, Unicode, bytes

### Why not use code points as tokens?
Code points can explode, one integer per character, so use bytes instead.
Bytes are integers 0 - 255.

### Why UTF-8?
plain ASCII stays exactly 1 byte, so English and code are compact, and it's the dominant encoding for text on the web.

### Why can decoding a single token fail?
Some text cannot be represented as single integer in UTF-8.
ASCII = 1 byte
ACCENTS = 2 bytes
KOREAN = 3 bytes 
EMOJI = 4 bytes 

3 and 4 bytes need all the sequence to generate significant meaning, so pick the second byte of an emoji will result in fail decoding

### What surprised me

Base vocabulary {i: bytes([i]) for i in range(256)} can represent every thing 


## Phase 5: Regex splitting
*(Draft written by Claude at the user's request. Rewrite in your own words when you can.)*

Why split at all: BPE merges only inside one chunk, so no token can cross a chunk boundary (for example a word and a number).
At each position `regex.findall` tries the alternatives left to right; the first one that matches wins.

### `'(?i:[sdmt]|ll|ve|re)`
An apostrophe followed by `s d m t`, `ll`, `ve` or `re`, in any case: `'s`, `'t`, `'LL`. So `don't` becomes ` don` + `'t`.

### `[^\r\n\p{L}\p{N}]?+\p{L}+`
Letters (any language), with at most one character in front that is not a letter, digit or newline. That character is usually the space, so ` world` is one chunk and the space sticks to the next word. `?+` means it never gives that character back.

### `\p{N}{1,3}`
One to three digits. `12345678` becomes `123`, `456`, `78`.

### ` ?[^\s\p{L}\p{N}]++[\r\n]*`
Punctuation or symbols (not space, letter or digit), with an optional space in front and any newlines after: ` !?`, `...`, `.\n`.

### `\s*[\r\n]`
Any whitespace that ends in a newline, taken as one chunk: `a \n b` gives `a`, ` \n`, ` b`. It keeps blank lines (`\n\n`) and indentation before a newline together.

### `\s+(?!\S)`
A run of whitespace that is **not followed by a non-space character**. `(?!\S)` is a negative lookahead: "the next character must not be a non-space". If the run is followed by a word, the regex backs off by one character, so the **last whitespace character is left over for the word** that follows. This is what makes ` b` (space + start of word) work:
- `a  b` (two spaces) gives `a`, ` `, ` b`: the first space becomes its own chunk, the second sticks to `b`.
- `a   b` (three) gives `a`, `  `, ` b`.
- At the **end of the text** nothing follows, so the whole run matches: `a  ` gives `a`, `  `.

### `\s+`
Fallback: whitespace of any length. It only gets a turn when the earlier alternatives failed, for example a single space before a digit (`a  1` gives `a`, ` `, ` `, `1`, because digits never take a leading space).

### Why this design
A space belongs to the **start of the next word** (` b`), because that is how words appear in text. When there are several spaces, only the last one can join the word, so the extra ones need their own chunk. Without `(?!\S)`, the run `   ` would swallow the space that ` b` needs.

### Prediction: `"It's 2026!"`
Real output: `['It', "'s", ' ', '202', '6', '!']`
Why: digits chunks never take a leading space, so the space before `2026` is left over and becomes its own chunk, and `2026` is cut into `202` + `6`.

### What surprised me
- A space before a number is a separate chunk, unlike a space before a word.
