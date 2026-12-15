# Can explain BPE training and predicts encode correctly

User explained training in their own words (merges stack on merges) and, before reading `encode`, correctly predicted `aab` -> Zb, `abaaab` -> abX, and "earliest merge first". Misconception corrected: they thought training stops when no pair repeats (it stops at the merge budget or with no pairs). Not yet shown: *why* earliest-first is required.
