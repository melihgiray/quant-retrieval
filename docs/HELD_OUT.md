# Held-out test

Written before the test split was scored, so the plan cannot follow the result.

The test split is 797 questions asked between 13 December 2021 and 31 March 2024,
all newer than anything used for training or validation. It is scored once.

**Systems.** Four, with the settings already chosen on validation: BM25, frozen
MiniLM, tuned MiniLM (batch 64, epoch 3), and BM25 fused with the tuned encoder.
Their configs are in `configs/test/` and differ from the validation configs only in
split, run name and output path. No other checkpoint or reranker is scored on test.

**Primary comparison.** Tuned against frozen MiniLM on nDCG@10. It asks whether
fine-tuning helped on questions the project never looked at.

**Secondary comparisons.** Fusion against the tuned encoder, on nDCG@10 and on
Recall@100. On validation only the recall gain held up.

All three use the paired bootstrap from `scripts/compare_runs.py`: 10,000 resamples,
seed 17, 95 percent interval. The result is reported whatever it is, and nothing is
retuned afterwards.

## Running it

`run_held_out_test.sh` first scores the fused system on validation again and stops
unless it matches the published 0.5550 to within 0.0005. That checks the checkpoint
and dataset are the ones behind the published table. It then scores the four systems
on test, runs the comparisons, and regenerates RESULTS.md. It refuses to run if any
test result already exists.
