"""FA4/TK portability receipt contract tests: computed verdicts, never stamped.

Every verdict is derived in-package from measured rankings; every integrity
break must fail closed; timing never gates; probes stay honest.
"""
import copy
import inspect
import json

import pytest

from szl_retrieval_bench.bm25 import BM25
from szl_retrieval_bench.portability import (
    CANDIDATE_ENGINES,
    GENESIS,
    PORTABILITY_LABELS,
    PORTABILITY_SCHEMA,
    PortabilityChain,
    build_attempt_bundle,
    candidate_rankings_for,
    dump_receipts,
    probe_engines,
    probe_machine,
    reference_rankings,
    strict_load_receipts,
    verify_receipts,
)
from szl_retrieval_bench.portability import _record_hash

CORPUS = [
    "common alpha",
    "common alpha alpha",
    "common",
    "common beta",
    "common gamma",
    "common delta alpha",
]
DOC_IDS = ["d1", "d2", "d3", "d4", "d5", "d6"]
QUERIES = ["common alpha", "alpha", "beta", "gamma delta"]


def make_bundle():
    return build_attempt_bundle(CORPUS, QUERIES, DOC_IDS)


def sign_reference_replay(chain, bundle=None):
    bundle = bundle or make_bundle()
    return chain.sign(bundle, reference_rankings(bundle), "bm25-replay")


def test_labels_cover_every_labeled_receipt_field():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = sign_reference_replay(chain)
    assert set(PORTABILITY_LABELS) <= set(receipt)
    assert receipt["labels"] == PORTABILITY_LABELS


def test_probe_engines_measures_all_lanes():
    probed = probe_engines()
    assert probed["label"] == "MEASURED"
    assert probed["schema"] == PORTABILITY_SCHEMA
    assert probed["reference"] == "bm25"
    assert set(probed["candidates"]) == set(CANDIDATE_ENGINES)
    assert all(probed["candidates"].values())


def test_probe_machine_honest():
    machine = probe_machine()
    assert machine["label"] == "MEASURED"
    assert isinstance(machine["cpu"], int) and machine["cpu"] >= 1
    assert machine["ram"] == "UNAVAILABLE" or isinstance(machine["ram"], (int, float))


def test_bundle_sha256_deterministic():
    assert make_bundle() == make_bundle()


def test_bundle_refuses_empty_corpus():
    with pytest.raises(ValueError):
        build_attempt_bundle([], QUERIES, [])


def test_bundle_refuses_empty_queries():
    with pytest.raises(ValueError):
        build_attempt_bundle(CORPUS, [], DOC_IDS)


def test_bundle_refuses_doc_ids_length_mismatch():
    with pytest.raises(ValueError):
        build_attempt_bundle(CORPUS, QUERIES, DOC_IDS[:-1])


def test_bundle_refuses_duplicate_doc_ids():
    with pytest.raises(ValueError):
        build_attempt_bundle(CORPUS, QUERIES, ["d1", "d1", "d3", "d4", "d5", "d6"])


def test_bundle_refuses_empty_doc_id():
    with pytest.raises(ValueError):
        build_attempt_bundle(CORPUS, QUERIES, ["d1", "", "d3", "d4", "d5", "d6"])


def test_bundle_refuses_non_string_doc_id():
    with pytest.raises(ValueError):
        build_attempt_bundle(CORPUS, QUERIES, ["d1", 2, "d3", "d4", "d5", "d6"])


def test_bundle_refuses_non_string_corpus_entry():
    with pytest.raises(ValueError):
        build_attempt_bundle(CORPUS + [42], QUERIES, DOC_IDS + ["d7"])


def test_bundle_refuses_non_string_query():
    with pytest.raises(ValueError):
        build_attempt_bundle(CORPUS, QUERIES + [7], DOC_IDS)


def test_bundle_refuses_tampered_sha():
    bundle = make_bundle()
    bundle["corpus"][0] = "tampered text"
    with pytest.raises(ValueError):
        reference_rankings(bundle)


def test_reference_rankings_recomputed_in_package():
    bundle = make_bundle()
    reference = reference_rankings(bundle)
    assert reference == reference_rankings(bundle)
    for ranking in reference:
        assert sorted(ranking) == sorted(DOC_IDS)


def test_reference_matches_bm25_directly():
    bundle = make_bundle()
    engine = BM25(bundle["corpus"])
    direct = [engine.rank(q, bundle["doc_ids"]) for q in bundle["queries"]]
    assert reference_rankings(bundle) == direct


def test_candidate_lanes_measured():
    bundle = make_bundle()
    for label in CANDIDATE_ENGINES:
        rankings = candidate_rankings_for(label, bundle)
        assert len(rankings) == len(QUERIES)
        for ranking in rankings:
            assert sorted(ranking) == sorted(DOC_IDS)


def test_unknown_candidate_lane_refused():
    with pytest.raises(ValueError):
        candidate_rankings_for("neural-embed", make_bundle())


def test_cross_lane_rankings_actually_differ():
    bundle = make_bundle()
    assert reference_rankings(bundle) != candidate_rankings_for("tfidf-dense", bundle)


def test_sign_computes_pass_on_reference_replay():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = sign_reference_replay(chain)
    assert receipt["verdict"] == "PASS"
    assert all(receipt["parity"])
    assert receipt["parity"] == [True] * len(QUERIES)


def test_sign_computes_honest_fail_on_cross_lane():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    receipt = chain.sign(bundle, candidate_rankings_for("tfidf-dense", bundle), "tfidf-dense")
    assert receipt["verdict"] == "FAIL"
    assert not all(receipt["parity"])


def test_sign_has_no_verdict_parameter():
    assert "verdict" not in inspect.signature(PortabilityChain.sign).parameters


def test_sign_refuses_candidate_count_mismatch():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    rankings = reference_rankings(bundle)[:-1]
    with pytest.raises(ValueError):
        chain.sign(bundle, rankings, "bm25-replay")


def test_sign_refuses_candidate_wrong_ranking_length():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    rankings = reference_rankings(bundle)
    rankings[0] = rankings[0][:-1]
    with pytest.raises(ValueError):
        chain.sign(bundle, rankings, "bm25-replay")


def test_sign_refuses_candidate_duplicate_doc():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    rankings = reference_rankings(bundle)
    rankings[0] = [rankings[0][0]] * len(DOC_IDS)
    with pytest.raises(ValueError):
        chain.sign(bundle, rankings, "bm25-replay")


def test_sign_refuses_candidate_missing_doc():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    rankings = reference_rankings(bundle)
    rankings[0] = ["foreign"] + rankings[0][1:]
    with pytest.raises(ValueError):
        chain.sign(bundle, rankings, "bm25-replay")


def test_sign_refuses_non_list_ranking_entry():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    rankings = reference_rankings(bundle)
    rankings[0] = "d1,d2,d3"
    with pytest.raises(ValueError):
        chain.sign(bundle, rankings, "bm25-replay")


def test_sign_refuses_empty_candidate_engine_label():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    with pytest.raises(ValueError):
        chain.sign(bundle, reference_rankings(bundle), "")


def test_sign_refuses_non_string_wall_ms():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    with pytest.raises(ValueError):
        chain.sign(bundle, reference_rankings(bundle), "bm25-replay", wall_ms="fast")


def test_chain_genesis_and_continuity():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    first = sign_reference_replay(chain)
    assert first["prev_hash"] == GENESIS == "0" * 64
    second = sign_reference_replay(chain)
    assert second["prev_hash"] == first["self_hash"]


def test_self_hash_recomputes():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = sign_reference_replay(chain)
    assert _record_hash(receipt) == receipt["self_hash"]


def test_verify_passes_untampered_mixed_chain():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    sign_reference_replay(chain)
    bundle = make_bundle()
    chain.sign(bundle, candidate_rankings_for("tfidf-dense", bundle), "tfidf-dense",
               wall_ms=12.5)
    assert chain.verify() is True
    assert verify_receipts(chain.chain) is True


def test_verify_fails_on_tampered_candidate_ranking():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = dict(sign_reference_replay(chain))
    receipt["candidate_rankings"][0] = list(reversed(receipt["candidate_rankings"][0]))
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_forged_verdict_even_with_recomputed_hash():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    receipt = dict(chain.sign(bundle, candidate_rankings_for("tfidf-dense", bundle),
                              "tfidf-dense"))
    assert receipt["verdict"] == "FAIL"
    forged = copy.deepcopy(receipt)
    forged["verdict"] = "PASS"
    forged["parity"] = [True] * len(QUERIES)
    forged["self_hash"] = _record_hash(forged)
    assert verify_receipts([forged]) is False


def test_verify_fails_on_broken_prev_hash():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    first = sign_reference_replay(chain)
    second = sign_reference_replay(chain)
    tampered = copy.deepcopy(second)
    tampered["prev_hash"] = "f" * 64
    assert verify_receipts([first, tampered]) is False


def test_verify_fails_on_reorder():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    first = sign_reference_replay(chain)
    second = sign_reference_replay(chain)
    assert verify_receipts([second, first]) is False


def test_verify_fails_on_wrong_schema():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = dict(sign_reference_replay(chain))
    receipt["schema"] = "szl.forged/v9"
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_tampered_reference_rankings():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = copy.deepcopy(sign_reference_replay(chain))
    receipt["reference_rankings"][0] = list(reversed(receipt["reference_rankings"][0]))
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_tampered_bundle_sha():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = copy.deepcopy(sign_reference_replay(chain))
    receipt["bundle"]["bundle_sha256"] = "0" * 64
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_tampered_labels():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = copy.deepcopy(sign_reference_replay(chain))
    receipt["labels"]["verdict"] = "MEASURED"
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is False


def test_verify_ignores_timing_never_gates():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = copy.deepcopy(sign_reference_replay(chain))
    receipt["timing"]["wall_ms"] = 10 ** 12
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is True


def test_verify_fails_on_non_list_input():
    assert verify_receipts({"schema": PORTABILITY_SCHEMA}) is False
    assert verify_receipts("not-a-chain") is False


def test_wall_ms_none_stays_unavailable_not_invented():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = sign_reference_replay(chain)
    assert receipt["timing"]["wall_ms"] is None
    assert receipt["timing"]["label"] == "REPORTED"
    assert receipt["timing"]["gates"] is False


def test_machine_recorded_verbatim():
    machine = {"cpu": 4, "ram": "UNAVAILABLE", "label": "MEASURED"}
    chain = PortabilityChain(machine=machine)
    receipt = sign_reference_replay(chain)
    assert receipt["machine"] == machine


def test_bundle_record_is_a_copy():
    bundle = make_bundle()
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    receipt = sign_reference_replay(chain, bundle)
    bundle["corpus"][0] = "mutated after signing"
    assert verify_receipts([receipt]) is True


def test_honest_fail_receipt_is_valid_evidence():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    bundle = make_bundle()
    receipt = chain.sign(bundle, candidate_rankings_for("rrf-hybrid", bundle),
                         "rrf-hybrid", wall_ms=3.0)
    expected_parity = [c == r for c, r in zip(receipt["candidate_rankings"],
                                              receipt["reference_rankings"])]
    assert receipt["parity"] == expected_parity
    assert receipt["verdict"] == ("PASS" if all(expected_parity) else "FAIL")
    assert chain.verify() is True


def test_roundtrip_dump_strict_load_verify():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    sign_reference_replay(chain)
    bundle = make_bundle()
    chain.sign(bundle, candidate_rankings_for("tfidf-dense", bundle), "tfidf-dense")
    text = dump_receipts(chain)
    loaded = strict_load_receipts(text)
    assert loaded == chain.chain
    assert verify_receipts(loaded) is True


def test_strict_load_refuses_duplicate_keys():
    text = '[{"schema": "a", "schema": "b"}]'
    with pytest.raises(ValueError):
        strict_load_receipts(text)


def test_strict_load_refuses_nan():
    with pytest.raises(ValueError):
        strict_load_receipts('[{"wall_ms": NaN}]')


def test_strict_load_refuses_infinity():
    with pytest.raises(ValueError):
        strict_load_receipts('[{"wall_ms": Infinity}]')


def test_strict_load_refuses_non_list():
    with pytest.raises(ValueError):
        strict_load_receipts('{"schema": "szl.retrieval.portability/v1"}')


def test_dump_is_canonical_json():
    chain = PortabilityChain(machine={"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"})
    sign_reference_replay(chain)
    text = dump_receipts(chain)
    parsed = json.loads(text)
    assert parsed == chain.chain
    assert text == json.dumps(chain.chain, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, allow_nan=False)
