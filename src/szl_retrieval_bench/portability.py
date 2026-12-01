"""FA4/TK-style portability receipts for the retrieval ranking engine.

The engine of this lane is the ranking engine: the BM25 sparse baseline, the
tfidf-dense lane, and RRF hybrid fusion. A portability receipt records PARITY
of the same provider-attempt bundle (corpus, queries, doc ids) replayed by a
candidate ranking engine against the reference BM25 engine over the ranked
split — one ranked doc-id list per query.

Contract (canonical FA4/TK absorb pattern, adapted to this repo's engine):

- ``sign`` recomputes the reference IN-PACKAGE via BM25 and COMPUTES the
  verdict: exact per-query ranked-list equality is ``PASS``; a mismatch is an
  honest ``FAIL`` that is always allowed. No caller can stamp a verdict —
  ``sign`` accepts no verdict argument and the verdict is never read from the
  candidate side of the contract.
- Receipts hash-chain on ``prev_hash`` (genesis = 64 zeros) with a
  whole-record canonical-JSON sha256, mirroring the house ``ReceiptChain``
  idiom (``receipts.GENESIS`` + canonical bytes).
- ``verify_receipts`` is fail-closed and recomputes everything from the
  records on any host; it needs no live probes. ``strict_load_receipts``
  refuses duplicate JSON keys, NaN and Infinity.
- Timing is REPORTED and never gates. Machine probes measure cpu and ram
  honestly; anything unmeasurable is ``UNAVAILABLE``, never guessed.
- Stdlib only, no network, no model calls. Never speed-as-correctness: a
  portability receipt proves ranking parity, not performance.
"""
import hashlib
import json
import os

from .bm25 import BM25
from .dense import TfidfDense
from .fuse import rrf
from .receipts import GENESIS, _canonical

PORTABILITY_SCHEMA = "szl.retrieval.portability/v1"
REFERENCE_ENGINE = "bm25"
CANDIDATE_ENGINES = ("bm25-replay", "tfidf-dense", "rrf-hybrid")

PORTABILITY_LABELS = {
    "bundle": "MEASURED",
    "reference_rankings": "DERIVED",
    "candidate_rankings": "MEASURED",
    "verdict": "DERIVED",
    "parity": "DERIVED",
    "timing": "REPORTED",
    "machine": "MEASURED",
}

_BUNDLE_KEYS = ("corpus", "queries", "doc_ids")


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _bundle_body(bundle):
    return {k: bundle[k] for k in _BUNDLE_KEYS}


def _require_bundle(bundle):
    """Fail-closed structural validation of an attempt bundle."""
    if not isinstance(bundle, dict):
        raise ValueError("bundle must be a dict")
    for key in _BUNDLE_KEYS:
        if key not in bundle:
            raise ValueError(f"bundle missing key: {key}")
    corpus, queries, doc_ids = (bundle[k] for k in _BUNDLE_KEYS)
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("bundle corpus must be a non-empty list of documents")
    if not isinstance(queries, list) or not queries:
        raise ValueError("bundle queries must be a non-empty list")
    if not isinstance(doc_ids, list) or len(doc_ids) != len(corpus):
        raise ValueError("bundle doc_ids must match corpus length")
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("bundle doc_ids must be unique")
    for doc in corpus:
        if not isinstance(doc, str):
            raise ValueError("bundle corpus entries must be strings")
    for query in queries:
        if not isinstance(query, str):
            raise ValueError("bundle queries must be strings")
    for doc_id in doc_ids:
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("bundle doc_ids must be non-empty strings")
    if "bundle_sha256" not in bundle:
        raise ValueError("bundle missing bundle_sha256")
    if _sha256(_canonical(_bundle_body(bundle))) != bundle["bundle_sha256"]:
        raise ValueError("bundle_sha256 does not match bundle contents")


def build_attempt_bundle(corpus, queries, doc_ids):
    """Build a deterministic attempt bundle with its canonical sha256."""
    bundle = {"corpus": list(corpus), "queries": list(queries), "doc_ids": list(doc_ids)}
    bundle["bundle_sha256"] = _sha256(_canonical(_bundle_body(bundle)))
    _require_bundle(bundle)
    return bundle


def reference_rankings(bundle):
    """Recompute the reference rankings IN-PACKAGE via the BM25 baseline."""
    _require_bundle(bundle)
    engine = BM25(bundle["corpus"])
    return [engine.rank(query, bundle["doc_ids"]) for query in bundle["queries"]]


def candidate_rankings_for(engine_label, bundle):
    """MEASURE the named in-package candidate lane over the bundle; never guess."""
    _require_bundle(bundle)
    if engine_label == "bm25-replay":
        return reference_rankings(bundle)
    if engine_label == "tfidf-dense":
        engine = TfidfDense(bundle["corpus"])
        return [engine.rank(q, bundle["doc_ids"]) for q in bundle["queries"]]
    if engine_label == "rrf-hybrid":
        sparse, dense = BM25(bundle["corpus"]), TfidfDense(bundle["corpus"])
        return [rrf([sparse.rank(q, bundle["doc_ids"]),
                     dense.rank(q, bundle["doc_ids"])])
                for q in bundle["queries"]]
    raise ValueError(f"unknown candidate engine label: {engine_label!r}")


def _validate_candidate_rankings(bundle, candidate_rankings):
    """Fail-closed structural validation: each ranking orders every doc id once."""
    if not isinstance(candidate_rankings, list):
        raise ValueError("candidate_rankings must be a list")
    if len(candidate_rankings) != len(bundle["queries"]):
        raise ValueError("candidate_rankings must hold one ranking per query")
    doc_ids = list(bundle["doc_ids"])
    expected = sorted(doc_ids)
    for i, ranking in enumerate(candidate_rankings):
        if not isinstance(ranking, list):
            raise ValueError(f"query {i}: candidate ranking must be a list")
        if len(ranking) != len(doc_ids):
            raise ValueError(f"query {i}: candidate ranking must order every doc id")
        if len(set(ranking)) != len(ranking):
            raise ValueError(f"query {i}: candidate ranking contains duplicate doc ids")
        if sorted(ranking) != expected:
            raise ValueError(f"query {i}: candidate ranking must be a permutation of doc_ids")
        for doc_id in ranking:
            if not isinstance(doc_id, str):
                raise ValueError(f"query {i}: candidate ranking entries must be strings")


def probe_engines():
    """MEASURE which ranking lanes execute on this host; never guess."""
    corpus = ["alpha beta gamma", "beta gamma delta", "gamma delta epsilon"]
    doc_ids = ["d1", "d2", "d3"]
    query = "beta gamma"
    lanes = {}

    def executes(ranking):
        return (isinstance(ranking, list) and sorted(ranking) == sorted(doc_ids)
                and all(isinstance(d, str) for d in ranking))

    sparse = BM25(corpus)
    lanes["bm25"] = executes(sparse.rank(query, doc_ids))
    dense = TfidfDense(corpus)
    lanes["tfidf-dense"] = executes(dense.rank(query, doc_ids))
    lanes["rrf-hybrid"] = executes(rrf([sparse.rank(query, doc_ids),
                                        dense.rank(query, doc_ids)]))
    return {
        "schema": PORTABILITY_SCHEMA,
        "reference": REFERENCE_ENGINE,
        "candidates": {
            "bm25-replay": bool(lanes["bm25"]),
            "tfidf-dense": bool(lanes["tfidf-dense"]),
            "rrf-hybrid": bool(lanes["rrf-hybrid"]),
        },
        "label": "MEASURED",
    }


def probe_machine():
    """MEASURE cpu and ram honestly; anything unmeasurable is UNAVAILABLE."""
    machine = {"cpu": os.cpu_count(), "ram": "UNAVAILABLE", "label": "MEASURED"}
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        machine["ram"] = int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        try:
            import resource
            machine["ram"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except Exception:
            machine["ram"] = "UNAVAILABLE"
    return machine


def _record_hash(receipt):
    body = {k: v for k, v in receipt.items() if k != "self_hash"}
    return _sha256(_canonical(body))


class PortabilityChain:
    """Append-only chain of computed portability receipts (house ReceiptChain idiom)."""

    def __init__(self, machine=None):
        self.chain = []
        self._machine = dict(machine) if machine is not None else probe_machine()

    def sign(self, bundle, candidate_rankings, candidate_engine, wall_ms=None):
        """Recompute the reference in-package and COMPUTE the parity verdict."""
        _require_bundle(bundle)
        if not isinstance(candidate_engine, str) or not candidate_engine:
            raise ValueError("candidate_engine must be a non-empty string")
        _validate_candidate_rankings(bundle, candidate_rankings)
        if wall_ms is not None and not isinstance(wall_ms, (int, float)):
            raise ValueError("wall_ms must be a number or None")
        reference = reference_rankings(bundle)
        parity = [candidate == ref for candidate, ref in zip(candidate_rankings, reference)]
        verdict = "PASS" if all(parity) else "FAIL"
        prev = self.chain[-1]["self_hash"] if self.chain else GENESIS
        receipt = {
            "schema": PORTABILITY_SCHEMA,
            "bundle": {
                "corpus": list(bundle["corpus"]),
                "queries": list(bundle["queries"]),
                "doc_ids": list(bundle["doc_ids"]),
                "bundle_sha256": bundle["bundle_sha256"],
            },
            "reference_engine": REFERENCE_ENGINE,
            "candidate_engine": candidate_engine,
            "reference_rankings": reference,
            "candidate_rankings": [list(r) for r in candidate_rankings],
            "parity": parity,
            "verdict": verdict,
            "labels": dict(PORTABILITY_LABELS),
            "machine": dict(self._machine),
            "timing": {"wall_ms": wall_ms, "label": "REPORTED", "gates": False},
            "prev_hash": prev,
        }
        receipt["self_hash"] = _record_hash(receipt)
        self.chain.append(receipt)
        return receipt

    def verify(self):
        return verify_receipts(self.chain)


def verify_receipts(receipts):
    """Fail-closed, probe-free verification: recompute everything from records."""
    if not isinstance(receipts, list):
        return False
    prev = GENESIS
    for receipt in receipts:
        if not isinstance(receipt, dict):
            return False
        if receipt.get("schema") != PORTABILITY_SCHEMA:
            return False
        if receipt.get("prev_hash") != prev:
            return False
        if _record_hash(receipt) != receipt.get("self_hash"):
            return False
        bundle = receipt.get("bundle")
        try:
            _require_bundle(bundle)
            _validate_candidate_rankings(bundle, receipt.get("candidate_rankings"))
        except (ValueError, TypeError):
            return False
        if receipt.get("reference_engine") != REFERENCE_ENGINE:
            return False
        reference = reference_rankings(bundle)
        if receipt.get("reference_rankings") != reference:
            return False
        parity = [candidate == ref
                  for candidate, ref in zip(receipt["candidate_rankings"], reference)]
        verdict = "PASS" if all(parity) else "FAIL"
        if receipt.get("verdict") != verdict or receipt.get("parity") != parity:
            return False
        if receipt.get("labels") != PORTABILITY_LABELS:
            return False
        prev = receipt["self_hash"]
    return True


def _no_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON key refused: {key}")
        seen[key] = value
    return seen


def _refuse_non_finite(name):
    raise ValueError(f"non-finite JSON constant refused: {name}")


def strict_load_receipts(text):
    """Parse a receipt list, refusing duplicate keys, NaN and Infinity."""
    data = json.loads(text, object_pairs_hook=_no_duplicate_keys,
                      parse_constant=_refuse_non_finite)
    if not isinstance(data, list):
        raise ValueError("receipt file must be a JSON list of receipts")
    return data


def dump_receipts(chain):
    """Serialize a chain (or receipt list) to strict canonical JSON text."""
    receipts = chain.chain if isinstance(chain, PortabilityChain) else chain
    return json.dumps(receipts, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
