# Prepared-corpus retrieval benchmark

The repeated-query path previously read the KB, rebuilt evidence units and
tokenized/indexed them for every query. `prepare_corpus()` now creates an
explicit snapshot reused through `retrieve(..., prepared_corpus=corpus)`.
The existing RRF/BGE experiment opts into reuse because it holds its KB fixed.
Ordinary `retrieve()` calls still read fresh files.

## Recorded result

The [raw five-pair capture](recorded-2026-12-13.json) includes complete result
digests, CPU times, per-query latency summaries, corpus construction counts,
hardware, source hashes and the excluded warmup pair.

| Fixed 120-query batch | Before | After |
| --- | ---: | ---: |
| Median elapsed time | 13,228.33 ms | 5,852.05 ms |
| Median process CPU time | 12,359.38 ms | 5,546.88 ms |
| Corpus/index constructions per batch | 120 | 1 |

This is **55.76% less batch elapsed time / 2.26x speedup** on the recorded
machine. Every measured pair preserved all 120 complete JSON outputs, not
only the top result. Improvement is `1 - median(after) / median(before)`.
The benchmark runs serial fresh child processes, excludes one warmup pair,
alternates before/after order for five pairs and does not enable a profiler.

The 120 inputs are constructed from 60 source-derived targets with two query
variants. Timing includes preparing the corpus and hashing complete outputs,
but excludes imports and process startup. This measures **lexical retrieval**;
embedding, BGE reranking, Ollama generation and end-to-end RAG latency are not
included. It does not establish relevance quality or production performance.

## Reproduce

Requirements: Python 3.11+, Git and a compatible historical KB snapshot. No
neural models or third-party Python packages are needed for this benchmark.
Run from the repository root. Choose new sibling paths for the commands below.

```sh
git worktree add --detach ../retrieval-before d8255dd193cb0acff0b4263ae73fb57400f30af0
git -c core.autocrlf=false clone https://github.com/XuanSang2005/KnowledgeBase_SoftwareArchitect.git ../architecture-kb-benchmark
git -C ../architecture-kb-benchmark -c core.autocrlf=false checkout --detach 5c0c442c35cb582c4b7ae7c87884ece2155b5c29
python benchmarks/retrieval/validate.py --kb-root ../architecture-kb-benchmark
python benchmarks/retrieval/benchmark.py --baseline-repo ../retrieval-before --kb-root ../architecture-kb-benchmark --trials 5
```

Keeping LF line endings matters because the historical KB verifies source
hashes. `runs/result.json` and the per-trial files are ignored by Git. The
runner rejects a baseline checkout whose HEAD differs from the pinned commit.
Use `--output PATH` to choose a separate output directory. `--trials 1` is a
functional smoke check; use the default five pairs for a performance comparison.
Keep the machine otherwise idle and compare results on the same machine.

## Snapshot contract and correctness

- Rebuild after changing any KB files; there is no automatic filesystem cache
  invalidation. Keep the KB unchanged throughout a batch.
- The caller treats snapshot internals as read-only. Configuration mappings
  are copied and frozen; incompatible KB roots/configurations are rejected.
- Returned corpus metadata is copied so modifying a result does not poison
  subsequent queries. Dense and reranker calls are not cached by this change.
- Six added tests cover snapshot reuse, output isolation, configuration/root
  rejection, fresh default reads and equivalence with deterministic model
  adapters. Together with existing deterministic suites, 29 tests passed.

The recorded results were captured before the publication commit; their
product source hashes identify the exact measured implementation. Portable
runners retain the timed worker used for that capture. This change and its
benchmark were developed with AI assistance and are presented for review.

## Actual neural embedding benchmark

The [neural capture](recorded-neural-2026-12-13.json) runs actual
`sentence-transformers/paraphrase-albert-small-v2` weights pinned to commit
`9d490b476eb5291c7885bb6d4961318740493cf2`, through the existing embedding
adapter, BM25F and RRF. It samples every fifth target's English paraphrase
from the existing fixture: 12 distinct inputs.

Across three paired trials after an excluded warmup pair, median batch time
falls from **1,266.04 to 941.70 ms (25.62%)**. All 12 complete outputs match in
every pair, including unchanged top-5 target hits (11/12). Each measured worker
makes 13 actual uncached query encodings: 12 paraphrases plus the shared context
query. Model weights and the fixed corpus embeddings are warmed equally before
timing, using the experiment's existing corpus cache; corpus snapshot creation,
query inference and full-result hashing remain inside the timer.

This is warm-corpus **hybrid retrieval**, not cold model startup, BGE reranking,
generation, independent relevance evaluation or production latency. The model
is a benchmark adapter choice, not a newly trained model. Raw timings, complete
digests, model revision and library versions are retained. Hash equality is
checked within each pair; paths/library versions can change hashes across
machines. Use the same baseline checkout and historical KB described above.

```sh
# Install the repository's semantic extras in an isolated environment first.
python benchmarks/retrieval/download-neural-model.py
python benchmarks/retrieval/neural-benchmark.py --baseline-repo ../retrieval-before --kb-root ../architecture-kb-benchmark
```

The download helper is pinned to the recorded revision and writes only to the
ignored `runs` directory. Neural comparisons use four CPU threads and fresh
processes; model download, imports and corpus-embedding warmup are excluded.
