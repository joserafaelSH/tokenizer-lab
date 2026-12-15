# Join token bytes first, decode once

User first thought Korean/emoji "overflow" UTF-8, that decode([A, B]) of a split character errors, and that the fix is forcing one token. After correction they answered that only the last streamed token yields the emoji (they expected '?' for earlier calls; the incremental decoder returns ''). Revisit in later quizzes: UTF-8 unit vs character, and why UTF-8 over UTF-16.
