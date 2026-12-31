# quant-retrieval

Semantic search over quantitative finance Q&A from quant.stackexchange.com.
Ask a question in plain English, get back the answers that actually address it.

The search box is the visible part. The work underneath is an embedding model
fine-tuned with a contrastive loss written in PyTorch, measured against BM25 and
off-the-shelf embeddings on held-out questions the model never saw.

Status: in progress. The dataset, the evaluation harness, both baselines, the
fine-tuned model, a round of ablations, hybrid retrieval, and a cross-encoder
reranker are all built and measured. Every comparison now carries a confidence
interval from a paired bootstrap. The local search page and its container setup
are built. Publishing the model files and hosting the container remain. Results
land in RESULTS.md as they are produced, and no number appears there that did
not come out of the harness.

## Where it stands

On the held-out test split, ranking all 26,152 answers for each of 797 questions
newer than anything used for training or tuning:

| | nDCG@10 | Recall@100 |
| --- | ---: | ---: |
| BM25 | 0.3765 | 0.6964 |
| MiniLM, off the shelf | 0.4668 | 0.8532 |
| MiniLM, fine-tuned here | 0.5272 | 0.8896 |
| BM25 and the tuned model, fused | 0.5127 | 0.9009 |

Fine-tuning is worth +0.0603 nDCG@10 over the same encoder untrained (95 percent
interval +0.0445 to +0.0761, p < 0.001), after about eight minutes of training on a
laptop. The test was scored once, with the systems and comparisons written down
first in [docs/HELD_OUT.md](docs/HELD_OUT.md).

Fusing BM25 with the tuned model did not hold up. It had the best validation score,
0.5550, and a validation gain in Recall@100. On the test split neither its ranking
(-0.0145) nor its recall (+0.0113) differs from the tuned model by more than noise.
The simpler system is the better choice.

RESULTS.md has the full table and what each row means. Four findings worth
skipping to, two of which are negative:

- Batch size is part of the objective, not just a speed knob, because in-batch
  negatives are the training signal. It climbs from 16 to 64, though 32 and 64
  are indistinguishable on this validation set.
- CLS pooling is much worse than mean pooling here, worse even than not training
  at all, because the base model was distilled with mean pooling.
- Mining hard negatives, the obvious next gain, did nothing for ranking and cost
  recall. Written up with why, rather than dropped.
- The cross-encoder reranker makes every pipeline worse, and undertraining is
  not the reason. Four measurements ruled that out and pointed at the training
  distribution instead: it had only ever seen mined hard negatives, so it never
  learned to reject an off-topic document. Retraining with random negatives
  mixed in took it from 43 to 85 percent against random distractors and
  improved every pipeline, and it still costs more than it gives. The diagnosis
  was right and the fix was not enough, which RESULTS.md says in those words.

## Running it

Python 3.11 or newer.

    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"
    python scripts/download_data.py
    python scripts/build_dataset.py

The first script pulls the 55 MB dump from archive.org. The second turns it into
`data/processed/{corpus,queries,qrels}.parquet` and writes the counts to
`results/dataset_stats.json`. Together they take about a minute.

Then train and score a model:

    python scripts/train.py --config configs/base.yaml
    python scripts/evaluate.py --config configs/minilm_tuned_epoch3.yaml --output results/tuned_new.json
    python scripts/make_results_table.py

Training writes one checkpoint per epoch and resumes with `--resume` if it stops.
`configs/smoke.yaml` runs the same loop on 512 pairs in about fifteen seconds,
which is the fast way to check a change before starting a real run.

Pipelines are described entirely by config. A reranking run nests its base
retriever, which can itself be a fusion of two others, and the whole tree is
written into the result file as provenance:

    python scripts/mine_negatives.py --config configs/negatives.yaml
    python scripts/train_reranker.py --config configs/reranker.yaml
    python scripts/evaluate.py --config configs/hybrid_rerank.yaml --output results/rerank_new.json

Every experiment records its configuration, seed and source revision. Use the
same revision and dataset when reproducing a historical number; changes such
as corrected tie-breaking can change rankings. `./run_ablations.sh` takes run
names and works through them in order.

Evaluation protects existing result files. Choose a new `--output` filename or
explicitly use `--overwrite` when intentionally replacing one. Held-out test
evaluation requires `--allow-test`; all tuning stays on validation queries.
[Benchmarking and error inspection](docs/BENCHMARKING.md) covers warmed pipeline
profiles, nested scaling corpora, controlled ANN sweeps and saved-query analysis.
[Verified index exports](docs/INDEXES.md) describes storage inspection and the
matched float32/float16 evaluation configs. These new configs have fixture
coverage, not newly measured model-quality results.
[Offline ANN analysis](docs/ANN.md) audits raw timing and recall samples, compares
measured settings within each corpus and identifies queries that lose neighbors.
New index exports also bind vectors to model and tokenizer file hashes; legacy
exports retain weaker checks until regenerated.
ANN sweeps can also use verified query caches in a separate process, keeping the
encoder and FAISS runtimes apart on macOS. The native path has a small real-FAISS
fixture test; full-corpus scaling measurements still need to be collected.

    pytest

### Search page

After building the dataset, training the model, and exporting the index:

    python -m scripts.start_demo

The page runs at `http://localhost:7860`. It serves the measured hybrid pipeline,
BM25 plus the tuned MiniLM encoder with reciprocal rank fusion. The reranker is
left out because both trained versions reduced validation quality.

[docs/DEMO.md](docs/DEMO.md) records the remote asset layout, container commands,
environment settings, and deployment checks. There is no hosted URL yet.

## Data

Posts come from the public Stack Exchange data dump for quant.stackexchange.com,
published on archive.org. The dump in use is dated 6 April 2024. User
contributions are licensed CC BY-SA 4.0 by their authors, and the dump itself is
not redistributed here.

The corpus is 26,152 answers. Queries are 11,474 questions, split by date so the
test set is the most recent questions rather than a random sample. docs/DATA.md
explains how answers are judged, how the splits avoid leaking duplicate
questions across the boundary, and what the known limitations are.
