# szl-retrieval-bench

<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

[![PyPI](https://img.shields.io/pypi/v/szl-retrieval-bench)](https://pypi.org/project/szl-retrieval-bench/) [![Python](https://img.shields.io/pypi/pyversions/szl-retrieval-bench)](https://pypi.org/project/szl-retrieval-bench/) [![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/szl-holdings/szl-retrieval-bench/badge)](https://scorecard.dev/viewer/?uri=github.com/szl-holdings/szl-retrieval-bench)

Honest retrieval benchmark lane for the SZL estate. Sparse BM25 baseline,
classical TF-IDF dense lane, RRF hybrid fusion, and ranking metrics
(nDCG@k, Recall@k, P@k, R-precision, MRR, MAP) with fairness gates and
hash-chained receipts.

Doctrine: a benchmark that cannot run returns `BLOCKED` with a reason.
It never fabricates a metric. Run states: `MEASURED | BLOCKED | INVALID | FAILED`.

An optional [offline extractive citation control](docs/extractive-citation-control.md)
rejects invented artifact IDs, invalid byte spans and altered quoted text against
hash-consistent **caller-declared** evidence. It does not verify factual truth,
source identity, inference quality or eliminate general model hallucinations.
It has no production model, Cloudflare, or Hugging Face runtime integration.

## Scope and data boundary

The synthetic answer fixture lane is synthetic-only and scores only caller-supplied synthetic question/answer fixtures. The optional citation control checks citations against hash-consistent caller-declared evidence. The evidence-admission ablation uses caller-declared `PASS | FAIL | UNKNOWN` axis states and returns `EVALUATED_OFFLINE`.

The optional [Clipstral offline evaluation lane](docs/clipstral-evaluation.md)
adds a runnable local-only text/image adapter using pinned reviewed source and
checkpoint bytes, plus content-bound embedding tables and cosine ranking.
It compares Clipstral and Ovis rankings in their separate native dimensions
under the existing common-input fairness gate. Missing weights fail closed;
the tiny random-weight CPU smoke is not upstream model quality evidence.
No GPU result, production serving or deployment authorization is implied.

## Install and verify

## What this is NOT

- The optional citation control does not verify factual truth, source identity, or inference quality.
- The optional citation control does not eliminate general model hallucinations.
- The repository has no production model, Cloudflare, or Hugging Face runtime integration.
- The evidence-admission adapter does not verify signatures, rights, or timestamps; `EVALUATED_OFFLINE` is not training or deployment authorization.
- The admission input SHA-256 checksum is not a signature.

```
pip install -e . pytest
python -m pytest tests/ -q                  # full offline suite
python -m szl_retrieval_bench.harness       # JSON demo; P@10 + R-precision in every lane/receipt
```

## Metric API

```python
from szl_retrieval_bench.metrics import precision_at_k, r_precision

ranked = ["d1", "d2", "d3", "d4", "d5"]
relevant = {"d1", "d3", "d9"}

assert precision_at_k(ranked, relevant, 2) == {
    "state": "MEASURED", "P@2": 0.5,
}
assert r_precision(ranked, relevant) == {
    "state": "MEASURED", "R_precision": 0.6667, "R": 3,
}
```

P@k always divides by `k`, including when fewer than `k` results were
returned. `k < 1` or a non-integer cutoff is `INVALID`; R-precision is
`INVALID` when there are no relevant documents. A valid ranking with no
overlap is `MEASURED` at `0.0` and remains present in per-query output,
aggregates, and receipts.

Complete or partial rankings must contain each document at most once.
`evaluate_run` rejects duplicate rankings as `INVALID`; direct `ndcg` and
`average_precision` calls raise `ValueError` for duplicates. This prevents
the same relevant document from inflating gain or average precision above
one. The standalone set-based P@k and R-precision APIs retain their existing
duplicate-counting behavior: repeated IDs never add another hit.

## Lanes

### Evidence-admission ablation (offline, source only)

The optional `szl_retrieval_bench.admission.evaluate_admission_ablation`
compares **the same fixed ranking and qrels** before and after a four-axis
zero-veto filter (integrity, license, freshness, derivation). Every axis is
a *caller-declared* `PASS | FAIL | UNKNOWN`—this adapter does not verify
signatures, rights or timestamps, so its return state is
`EVALUATED_OFFLINE`, never training or deployment authorization.

It emits an input SHA-256 checksum (not a signature), candidate and relevance
denominators, unknown/refused counts, and paired nDCG/Recall/P@k/R-precision/
MRR/MAP deltas **even when the gate harms recall**. No qrels are used to
choose admissions. [Research anchors, formulas, synthetic counterexample,
adversarial tests, and remaining gates](docs/evidence-admission-ablation.md).
Existing BM25, TF-IDF, RRF, CI release and provenance paths are unchanged.

### Synthetic answer fixtures

`python -m szl_retrieval_bench.fixture` scores only caller-supplied synthetic
question/answer fixtures with `fixture_exact_match_v1`: NFC normalization,
casefolding, collapsed Unicode whitespace, and strict equality retaining
punctuation and signs. It does not run retrieval, generation, or a provider.
External performance remains `UNMEASURED`; this is not an official LongMemEval,
LoCoMo, or STATE-Bench evaluation. The existing ranking APIs are unchanged.

Use a JSON array of `{question_id, question, answer}` objects and JSONL
`{question_id, hypothesis}` predictions, with unique nonempty string IDs:

```sh
python -m szl_retrieval_bench.fixture --dataset fixture.questions.json \
  --dataset-variant fixture --predictions fixture.predictions.jsonl \
  --system synthetic --judge fixture_exact_match_v1 --out fixture-receipts
```

Missing predictions count as incorrect; empty datasets, empty prediction sets,
all-empty hypotheses, duplicate/unknown IDs, malformed JSON, and unsupported
judge/dataset modes raise errors. Inputs are capped at 1 MiB and 1,000 rows.
The legacy `exact` option aliases strict fixture equality, never substring matching.

Each unique output directory retains input/source snapshots, verdicts, and an
unsigned hash-bound receipt. `fixture.verify_receipt(path,
expected_evaluator_sha256=trusted_digest)` recomputes consistency and optionally
checks an independently obtained source digest. It never executes the snapshot.
Unsigned coordinated rewrites are not authenticated evidence. Normal imports
honestly label source identity as an unverified file snapshot. Output and input
parents must be private, caller-owned local directories: portable link checks
do not defeat concurrent hostile directory replacement. See
[integration provenance](docs/fixture-provenance.md) for coverage and limits.

### Retrieval ranking

- `bm25` - stdlib BM25 (k1=1.5, b=0.75). No downloads, no network.
- `tfidf-dense` — classical dense retrieval: L2-normalized TF-IDF vectors,
  cosine similarity. Real dense-vector math, deterministic, honestly labeled
  classical (not a neural embedding). A neural adapter plugs into the same
  `rank(query, doc_ids)` interface without touching the harness.
- `hybrid_rrf` — RRF(k=60) fusion of BM25 and a pluggable dense ranker.
  Calling it without a dense ranker returns `BLOCKED`, by design.
  Each input ranking must have unique IDs. Hybrid adapter output must name
  only documents from the supplied corpus; malformed output is `INVALID`.
- `compare` — fairness gate: runs must have distinct `run_id` values and
  identical query sets, cutoffs, and `input_fingerprints`. Every measured
  lane records the `szl.retrieval-bench.inputs/v1` schema and SHA-256 digests
  of its ordered corpus, ordered query texts, and relevance judgments.
  These fingerprints are computed from the private snapshots used during
  evaluation, before calling an adapter. Corpus order is included because
  it determines stable tie breaks. Missing bindings, changed texts/qrels,
  or replayed run IDs make a comparison `INVALID`; older unbound results
  must be rerun before comparison.
- Receipts — every comparison can emit a SHA-256 hash-chained
  `UNSIGNED_HONEST` receipt. The receipt hashes the source harness declaration
  `szl-retrieval-bench`, input fingerprints, cutoff, run IDs, and leaderboard
  so downstream aggregators can detect changes to those recorded fields.
  This is a hashed source declaration, not issuer authentication: the chain
  proves integrity + order of its contents, not who produced them.
  A caller able to fabricate or rewrite every field can still fabricate
  an unsigned record; fingerprints do not certify ranking quality or prove
  that an external adapter used the declared corpus/model.

Multi-vector / late-interaction (ColBERT-style) lives in a separate lane:
different memory profile, different fairness constraints. Not mixed here.

## Changelog highlights

- current: reject duplicate ranking inflation and bind comparisons to
  ordered evaluation input fingerprints and distinct run IDs.
- current: comparison receipts bind the `szl-retrieval-bench` harness name in
  the hashed payload so Wave 1 consolidation can verify source declaration
  without inferring identity from a filename or caller-supplied label.
- v0.3.0: P@k and R-precision added to the metric API, all measured lanes,
  demo output, aggregate leaderboards, and hash-chained comparison receipts;
  invalid cutoffs and undefined R-precision fail closed.
- v0.2.0: dense lane added; fixed a latent circular-reference bug in
  receipted comparisons (found by the new three-lane test before push —
  receipts now embed a snapshot, never a self-reference).
- v0.1.0: BM25, RRF, metrics, fairness gates, receipts, CI.

Apache-2.0 · Doctrine v11 · SZL Holdings

Estate on Hugging Face: models, datasets and Spaces are published under the [SZLHOLDINGS](https://huggingface.co/SZLHOLDINGS) org.

## License

Apache-2.0 — see [LICENSE](LICENSE).
