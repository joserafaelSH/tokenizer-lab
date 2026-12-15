# Can pick the bottleneck from a measurement

Asked what to optimize for the 22.5 MB run, user chose split+count with the argument that distinct chunks can't be reduced further. Correct: it is ~89% of train time (2.46 of 2.76 s). Earlier mistake: used output compression ratio (bytes/token) to predict training-time scaling; corrected. Next: show that the merge loop's incremental update still matters versus recounting (6.9 s vs 0.37 s).
