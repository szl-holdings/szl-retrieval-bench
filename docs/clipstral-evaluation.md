# Clipstral: executable offline evaluation lane

`szl_retrieval_bench.clipstral.ClipstralAdapter` performs real text/image
inference when the reviewed local checkpoint and optional dependencies are
present. `embedding_bench` computes cosine rankings and the existing retrieval
metrics from content-bound embedding tables. The base package still has no
required ML dependencies or network behavior.

This is an offline evaluation candidate. This change does **not** establish
quality on an SZL corpus, GPU performance, production serving, or deployment
authorization. Source admission, a small architecture smoke, actual checkpoint
inference, and downstream retrieval quality are distinct checks.

## Model and source identity

| Candidate | Immutable revision | Native dimensions |
| --- | --- | --- |
| `mistralai/Mistral-Multimodal-Embed-1B` | `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff` | 1024 |
| `ATH-MaaS/Ovis-Omni-Embedding-3B` | `08547b8479edc10edc9878597438ebd076f74dff` | 2048 |

The Clipstral implementation is pinned to the
[official Hugging Face snapshot](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff).
Four upstream Python files are copied byte-for-byte under
`src/szl_retrieval_bench/_vendor/clipstral`, together with Apache-2.0 LICENSE,
attribution NOTICE, and a source/artifact checksum manifest. The adapter checks
the manifest's fixed digest and all vendored source hashes before importing
optional model modules. See the
[official model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/README.md)
for architecture, intended use and the upstream evaluation protocol. Vendor
scores are not SZL measurements. In particular, the card does not target OCR,
document-heavy inputs or code retrieval.

The combined upstream `processing_mistral_contrastive.py` is **not vendored**:
it calls the inherited image-fetching path and includes a video loader. This
adapter calls the reviewed image processor's `preprocess` method on already
decoded images. Model/config/tokenizer classes are explicit; there is no
`AutoModel`, `AutoProcessor`, dynamic repository code import, or URL fetch.

The Ovis pin and dimension come from the existing
[SZL worker](https://github.com/szl-holdings/platform/blob/main/services/substrate-py-workers/src/worker/ovis_omni.py)
observed on 2026-12-26. That worker is in `EVALUATION_HOLD`, with production
serving disabled. This repository supplies the comparison/export contract; it
does not implement or bypass the worker's pending qualification verifier.
Ovis output must be collected independently through its admitted evaluation
path. Padding Ovis vectors down/up to Clipstral's size does not align spaces.

## Pinned snapshot admission

Provision a **private, immutable, absolute local directory** containing exactly
the following five regular files from the pinned Clipstral revision. Obtaining
the checkpoint is an explicit operator step; neither the adapter nor a test
downloads model weights. Model-cache symlinks, extra files (including PEFT
adapter configuration), relative paths, parent traversal, and URLs are refused.
If using a Hugging Face cache, materialize regular copies into a separate
private directory. Do not include cache metadata or repository Python files.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `model.safetensors` | 2,483,290,508 | `e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641` |
| `tokenizer.json` | 17,078,379 | `4cf03ba7a9f5527b5fb6f948b14d683a17a12e152ff9c7195aef3964b2e98471` |
| `config.json` | 1,100 | `f8306d1cbdb96398bb60968cc9077f50b6b398c1a3d8c4812493248249b6fe65` |
| `preprocessor_config.json` | 191 | `045023a7b8ed56ffe6d284223e0fcaf8920076e4d4157f588fb154d8d6c24ab4` |
| `tokenizer_config.json` | 21,040 | `a55e663ce45dd79e88cf0360c67d6c37735851b3b77b9cb149ee22615e80a98a` |

The model/tokenizer SHA-256 values are the immutable HF LFS object identities;
the smaller file hashes were recomputed from the exact retrieved source bytes.
The loader verifies all bytes, uses `local_files_only=True`,
`trust_remote_code=False` and `use_safetensors=True`, and supplies an explicit
vendored configuration. It never accepts a fallback checkpoint or pickle file.

```sh
python -m szl_retrieval_bench.clipstral verify \
  --snapshot /private/models/clipstral-bfdaf7bd
```

A successful admission says `VERIFIED_LOCAL_BYTES` with
`inference_executed: false`. Missing/changed files produce `BLOCKED` from the CLI
and exit status 2, without metrics. File hashes provide consistency, not a
signature or proof of the publisher's identity. The installed adapter and its
dependencies remain part of the trusted environment.

Regular-file and symlink checks reduce accidental/path substitution hazards.
They do not sandbox a concurrent process that can replace the private parent
directories between verification and library loading. Keep the snapshot and
parents caller-owned and immutable for the adapter's lifetime. Run untrusted
workloads in an OS-isolated process with network disabled and resource limits.

## Runtime and input budgets

The `clipstral` optional extra records the exact direct dependencies used by the
CPU smoke: Torch 2.14.0, TorchVision 0.29.2, Transformers 5.25.0,
Tokenizers 0.23.3, Pillow 13.0.0 and OpenCV headless 5.1.0.95. Select a matching
CPU/CUDA Torch distribution explicitly in a separate environment; installing
the extra is not a GPU capacity check. For CPU, install Torch/TorchVision from
the official CPU wheel index before the extra. The general benchmark package
does not install these dependencies unless the extra is requested.

The default device is CPU with float32 weights. CUDA requires explicit
`device="cuda"`, an available local device and bf16 support. Perform the CPU
smoke before attempting any GPU evaluation. This adapter does not schedule
providers, start jobs, manage credentials, or change the production worker.
Actual checkpoint capacity and inference performance remain to be measured.

| Boundary | Limit/behavior |
| --- | --- |
| Inference batch | 1–8 items |
| Text | Nonempty UTF-8; at most 8,192 encoded bytes per item |
| Tokenized text | At most 512 tokens, including BOS/EOS; no silent truncation |
| EOS | Exactly one EOS at the end; embedded/early EOS rejected before forward |
| Text table | At most 1,024 rows; all text byte guards checked before inference |
| Image encoding | JPEG/PNG bytes only; no path, URL, stream, data URI or animation |
| Image compressed bytes | At most 8 MiB each |
| Image dimensions | Each side at most 8,192; at most 16 Mi pixels each |
| Image batch | At most 32 Mi pixels total, checked before pixel decoding |
| Image preprocessing | Upstream `keep_ratio`, 448 px, OpenCV `INTER_AREA`, RGB |
| Embedding tables | Exact IDs/dimensions, finite numeric values, nonzero vectors |
| Table size | At most 1,024 rows and 2,000,000 numeric components |
| Offline scorer | At most 50,000,000 query × corpus × dimension components |
| JSON CLI input | Regular local file, at most 64 MiB, duplicate keys/NaN refused |

Text strings are always encoded as text; embedded URLs in prose are never
dereferenced. Media URL strings are rejected. The model includes upstream
temporal layers, but this adapter exposes no video API or decoder. Extending
video support needs separate byte/frame/duration/resolution budgets and tests.

## Text encoding and retrieval

Create two JSON maps preserving evaluation order, for example:

```json
{"d1":"red flower in a field","d2":"blue sky above the sea"}
```

Encode the corpus and queries using the same admitted local checkpoint:

```sh
python -m szl_retrieval_bench.clipstral embed-text \
  --snapshot /private/models/clipstral-bfdaf7bd --inputs corpus.json \
  > corpus.clipstral.json
python -m szl_retrieval_bench.clipstral embed-text \
  --snapshot /private/models/clipstral-bfdaf7bd --inputs queries.json \
  > queries.clipstral.json
```

These commands perform real model inference; without the model they fail and
do not invent embeddings. A table binds the exact input ID/value pairs and
their insertion order, native model identity, vectors, and producer metadata.
Metadata records adapter/source digests, dependency versions, device, dtype
and preprocessing. No text is copied into the emitted embedding table.

The evaluation fixture supplies the same corpus/queries plus qrels and cutoff:

```json
{
  "corpus": {"d1":"red flower in a field","d2":"blue sky above the sea"},
  "queries": {"q1":"a red flower"},
  "qrels": {"q1":{"d1":1}},
  "k": 1
}
```

```sh
python -m szl_retrieval_bench.embedding_bench --fixture fixture.json \
  --corpus-embeddings corpus.clipstral.json \
  --query-embeddings queries.clipstral.json > ranking.clipstral.json
```

The scorer checks table checksums, exact input bindings, identical query/corpus
model identity, qrels coverage and budgets before computing scores. It uses
stable cosine ranking within one model's native space, preserving corpus order
on ties. L2 normalization is numerically scaled to handle extreme finite values.
Existing nDCG/Recall/P@k/R-precision/MRR/MAP definitions and qrels denominators
are reused, including relevant documents absent from the corpus as misses.

## Images and Ovis comparison

The Python API accepts bounded image bytes and binds their **exact file digest**:

```python
from pathlib import Path
from szl_retrieval_bench.clipstral import ClipstralAdapter, MAX_IMAGE_BYTES
from szl_retrieval_bench.embedding_bench import image_reference, run_embeddings

with Path("authorized-local-image.png").open("rb") as stream:
    image_bytes = stream.read(MAX_IMAGE_BYTES + 1)
encoder = ClipstralAdapter("/private/models/clipstral-bfdaf7bd")
document_table = encoder.image_table({"image1": image_bytes})
query_table = encoder.text_table({"q1": "a red flower"})
result = run_embeddings(
    {"image1": image_reference(image_bytes)}, {"q1": "a red flower"},
    {"q1": {"image1": 1}}, document_table, query_table, k=1,
)
```

Use the same immutable content references, queries, qrels and cutoff for Ovis.
After obtaining real Ovis vectors through its admitted evaluation path,
`make_embedding_table(inputs, vectors, model=OVIS, producer=...)` provides the
same export format. Never put 2048-dimensional Ovis query vectors against
1024-dimensional Clipstral document vectors. Score each lane separately,
then compare the rankings:

```python
import json
from szl_retrieval_bench.embedding_bench import compare_embeddings

with open("ranking.clipstral.json", encoding="utf-8") as stream:
    clipstral_run = json.load(stream)
with open("ranking.ovis.json", encoding="utf-8") as stream:
    ovis_run = json.load(stream)
comparison = compare_embeddings([clipstral_run, ovis_run])
```

The comparison rechecks content receipts and delegates to the existing harness
gate: same ordered corpus, query content, qrels, query set and cutoff; no replay
of an identical receipt. Runs are ranked by measured nDCG. This does not compute
confidence intervals, establish statistical superiority, or make a promotion
decision. A tie uses input run order, as in the existing harness.

Receipts are deterministic **for identical inputs, vector bytes and metadata**.
GPU kernels or dependency/hardware changes may produce different vectors;
bitwise inference reproducibility is not promised. No timestamp or random UUID
is part of the new ranking receipt identity. Existing ReceiptChain behavior is
unchanged and may wrap a result when desired.

An external embedding table is an unsigned caller assertion. Recomputing its
checksum does not prove which model generated it, authenticate its producer,
verify image rights, or prevent a coordinated rewrite. Every ranking/comparison
records `inference_provenance: UNVERIFIED_CALLER_ASSERTION`,
`scope: offline_embedding_ranking`, and `production_authorized: false` even if
caller metadata claims otherwise. Synthetic test metrics are not benchmark
results for either upstream model.

## Verification and remaining qualification

Run the stdlib/guard suite with `python -m pytest tests/ -q`. When the optional
ML dependencies are installed, `tests/test_clipstral_cpu.py` additionally:

- Instantiates the real reviewed architecture at tiny dimensions with random
  weights, saves safetensors, and reloads through the actual adapter path.
- Performs real text and image forwards and checks finite unit 1024-dimensional
  outputs, repeatability tolerance, native tokenization and image preprocessing.
- Blocks socket connections and marks HF/Transformers offline during the test.
- Proves the **production** admission verifier rejects those synthetic weights.
- Replaces admission only inside the test fixture for its known tiny checkpoint;
  the application has no equivalent bypass option.

The CPU module is explicitly skipped when optional ML dependencies are absent.
An ordinary base-package green CI is therefore not evidence that ML smoke ran.
The guards test input/byte limits, bad hashes, links, nonregular files, ambiguous
JSON, animations, early EOS, dimension/space mismatch, content/qrels mismatch,
extreme finite values, replay rejection, and honest metric degradation.

Before any production claim, run the real pinned checkpoint on a rights-cleared
SZL corpus, preserve input/embedding/metric receipts for both lanes, measure
latency and memory on the intended hardware, qualify Ovis's held worker, and
review the resulting quality/cost/operational evidence. No such model-quality
or GPU measurement is bundled with this implementation.
