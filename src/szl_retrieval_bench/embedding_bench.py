"""Bounded, offline ranking of supplied embeddings in separate model spaces.

MEASURED means the ranking/metrics were computed here. An unsigned embedding
file cannot prove which model produced its numbers, or authorize deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

from .harness import _aggregate, _snapshot_inputs, compare, evaluate_run

TABLE_SCHEMA = "szl.embedding-table/v1"
RECEIPT_SCHEMA = "szl.embedding-ranking/v1"
MAX_ROWS = 1024
MAX_DIMENSIONS = 4096
MAX_COMPONENTS = 2_000_000
MAX_SCORE_COMPONENTS = 50_000_000
MAX_JSON_BYTES = 64 * 1024 * 1024
CLIPSTRAL = {
    "repo_id": "mistralai/Mistral-Multimodal-Embed-1B",
    "revision": "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
    "dimensions": 1024,
}
OVIS = {
    "repo_id": "ATH-MaaS/Ovis-Omni-Embedding-3B",
    "revision": "08547b8479edc10edc9878597438ebd076f74dff",
    "dimensions": 2048,
}


def canonical_sha256(value):
    """Content checksum, not authentication; identical JSON gives identical bytes."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _inputs(inputs):
    if not isinstance(inputs, Mapping) or not 1 <= len(inputs) <= MAX_ROWS:
        raise ValueError(f"inputs must have 1..{MAX_ROWS} rows")
    rows = dict(inputs)
    if any(not isinstance(k, str) or not k or len(k) > 256
           or not isinstance(v, str) or len(v.encode("utf-8")) > 65536
           for k, v in rows.items()):
        raise ValueError("inputs must map bounded nonempty IDs to text/content references")
    return rows


def input_sha256(inputs):
    """Bind values AND insertion order, since equal-score ties use that order."""
    return canonical_sha256(list(_inputs(inputs).items()))


def image_reference(payload: bytes):
    """Bind the exact image file bytes; this reference is never dereferenced."""
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("image reference requires nonempty bytes")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _model(model):
    if not isinstance(model, Mapping) or set(model) != {"repo_id", "revision", "dimensions"}:
        raise ValueError("model needs repo_id, full revision, and native dimensions")
    model = dict(model)
    if (not isinstance(model["repo_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["repo_id"])
            or not isinstance(model["revision"], str)
            or not re.fullmatch(r"[0-9a-f]{40}", model["revision"])
            or type(model["dimensions"]) is not int
            or not 1 <= model["dimensions"] <= MAX_DIMENSIONS):
        raise ValueError("invalid model identity, revision, or dimensions")
    for known in (CLIPSTRAL, OVIS):
        if model["repo_id"].casefold() == known["repo_id"].casefold() and model != known:
            raise ValueError("known model must use the reviewed revision and native dimensions")
    return model


def _vectors(vectors, ids, dimensions):
    if not isinstance(vectors, Mapping) or set(vectors) != set(ids):
        raise ValueError("embedding IDs must match every input exactly")
    if len(ids) * dimensions > MAX_COMPONENTS:
        raise ValueError("embedding table exceeds component budget")
    result = {}
    for key in ids:
        row = vectors[key]
        if not isinstance(row, (list, tuple)) or len(row) != dimensions:
            raise ValueError(f"embedding {key!r} has the wrong dimensions")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in row):
            raise ValueError("embedding components must be finite numbers")
        try:
            values = [float(x) for x in row]
        except (OverflowError, ValueError) as error:
            raise ValueError("embedding components must be finite numbers") from error
        if any(not math.isfinite(x) for x in values):
            raise ValueError("embedding components must be finite numbers")
        # Scaling before the norm avoids overflow/underflow for finite inputs.
        scale = max(abs(x) for x in values)
        if scale == 0:
            raise ValueError("zero embeddings do not define cosine similarity")
        result[key] = values
    return result


def _unit(row):
    scale = max(abs(x) for x in row)
    scaled = [x / scale for x in row]
    norm = math.sqrt(math.fsum(x * x for x in scaled))
    return [x / norm for x in scaled]


def make_embedding_table(inputs, vectors, *, model, producer=None):
    """Create a reproducible, unsigned content-bound embedding artifact.

    ``producer`` is descriptive caller-supplied JSON. It is never a signature
    or evidence that inference happened. Image inputs use image_reference().
    """
    rows = _inputs(inputs)
    model = _model(model)
    vectors = _vectors(vectors, rows, model["dimensions"])
    if producer is None:
        producer = {"kind": "caller_supplied_embeddings"}
    if not isinstance(producer, Mapping):
        raise ValueError("producer must be a JSON object")
    encoded = json.dumps(dict(producer), allow_nan=False)
    if len(encoded.encode("utf-8")) > 16384:
        raise ValueError("producer metadata exceeds budget")
    body = {
        "schema": TABLE_SCHEMA,
        "model": model,
        "input_sha256": input_sha256(rows),
        "vectors": vectors,
        "producer": json.loads(encoded),
        "authentication": "UNSIGNED_HONEST",
    }
    return {**body, "sha256": canonical_sha256(body)}


def _check_table(table, inputs):
    if not isinstance(table, Mapping) or set(table) != {
        "schema", "model", "input_sha256", "vectors", "producer", "authentication", "sha256"
    }:
        raise ValueError("embedding table schema is invalid")
    if table["schema"] != TABLE_SCHEMA or table["authentication"] != "UNSIGNED_HONEST":
        raise ValueError("unsupported table schema or authentication claim")
    expected = make_embedding_table(inputs, table["vectors"], model=table["model"],
                                    producer=table["producer"])
    if table != expected:
        raise ValueError("embedding table content/hash/input binding mismatch")
    return expected


def run_embeddings(corpus, queries, qrels, corpus_table, query_table, *, k=10):
    """Score one model's vectors; never multiply vectors from different models.

    Text uses literal input text. Images use ``sha256:<file digest>`` content
    references from image_reference(), as exported by ClipstralAdapter.
    The returned receipt is deterministic for the supplied inputs/vectors.
    """
    try:
        corpus, queries = _inputs(corpus), _inputs(queries)
        corpus, queries, judgments, binding = _snapshot_inputs(corpus, queries, qrels)
        if set(judgments) != set(queries):
            raise ValueError("qrels must cover exactly the evaluated query IDs")
        documents = _check_table(corpus_table, corpus)
        questions = _check_table(query_table, queries)
        if documents["model"] != questions["model"]:
            raise ValueError("query and corpus vectors must share an identical model space")
        dim = documents["model"]["dimensions"]
        if len(corpus) * len(queries) * dim > MAX_SCORE_COMPONENTS:
            raise ValueError("scoring exceeds the offline component budget")
        if type(k) is not int or k < 1:
            raise ValueError("cutoff must be a positive integer")
    except (ValueError, TypeError, OverflowError) as error:
        return {"state": "INVALID", "reason": str(error)}

    normalized = {key: _unit(row) for key, row in documents["vectors"].items()}
    per_query, rankings = {}, {}
    for qid, row in questions["vectors"].items():
        query = _unit(row)
        scores = {doc: math.fsum(a * b for a, b in zip(query, normalized[doc]))
                  for doc in corpus}
        # Python's stable sort preserves original corpus order on ties.
        ranking = sorted(corpus, key=lambda doc: -scores[doc])
        rankings[qid] = ranking
        per_query[qid] = evaluate_run(ranking, judgments[qid], k)
        if per_query[qid]["state"] != "MEASURED":
            return {"state": "INVALID", "reason": per_query[qid].get("detail", "invalid qrels")}

    body = {
        "schema": RECEIPT_SCHEMA,
        "state": "MEASURED",
        "scope": "offline_embedding_ranking",
        "lane": "embedding:" + documents["model"]["repo_id"],
        "model": documents["model"],
        "k": k,
        "queries": len(queries),
        "corpus_size": len(corpus),
        "input_fingerprints": binding,
        "embedding_artifacts": {"corpus": documents["sha256"], "queries": questions["sha256"]},
        "rankings": rankings,
        "per_query": per_query,
        "aggregate": _aggregate(per_query),
        "inference_provenance": "UNVERIFIED_CALLER_ASSERTION",
        "production_authorized": False,
        "authentication": "UNSIGNED_HONEST",
    }
    digest = canonical_sha256(body)
    return {**body, "run_id": digest, "receipt_sha256": digest}


def compare_embeddings(runs):
    """Validate content receipts then reuse the harness's common-input gate."""
    if not isinstance(runs, (list, tuple)):
        return {"state": "INVALID", "reason": "runs must be a list"}
    snapshot = deepcopy(runs)
    for run in snapshot:
        if not isinstance(run, dict) or run.get("schema") != RECEIPT_SCHEMA:
            return {"state": "INVALID", "reason": "expected embedding ranking receipts"}
        body = {key: value for key, value in run.items()
                if key not in {"run_id", "receipt_sha256"}}
        try:
            digest = canonical_sha256(body)
        except (ValueError, TypeError, OverflowError):
            return {"state": "INVALID", "reason": "receipt is not finite JSON"}
        if run.get("run_id") != digest or run.get("receipt_sha256") != digest:
            return {"state": "INVALID", "reason": "ranking receipt checksum mismatch"}
    result = compare(snapshot)
    return {**result, "scope": "offline_embedding_ranking",
            "inference_provenance": "UNVERIFIED_CALLER_ASSERTION",
            "production_authorized": False}


def _read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("JSON input must be a bounded regular local file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("JSON input exceeds budget")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj

    def reject_constant(_):
        raise ValueError("nonfinite JSON")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, help="JSON corpus, queries, qrels, k")
    parser.add_argument("--corpus-embeddings", required=True)
    parser.add_argument("--query-embeddings", required=True)
    args = parser.parse_args(argv)
    try:
        fixture = _read_json(args.fixture)
        if not isinstance(fixture, dict) or set(fixture) != {"corpus", "queries", "qrels", "k"}:
            raise ValueError("fixture needs exactly corpus, queries, qrels, and k")
        result = run_embeddings(**fixture, corpus_table=_read_json(args.corpus_embeddings),
                                query_table=_read_json(args.query_embeddings))
    except (OSError, ValueError, TypeError, RecursionError) as error:
        result = {"state": "INVALID", "reason": str(error)}
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0 if result["state"] == "MEASURED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
