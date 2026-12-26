"""Synthetic numeric fixtures test evaluation, never model quality."""

from copy import deepcopy
import json

import pytest

from szl_retrieval_bench import embedding_bench as bench


MODEL = {"repo_id": "test/synthetic", "revision": "a" * 40, "dimensions": 2}
CORPUS = {"red": "red flower", "blue": "blue sky", "green": "green leaf"}
QUERIES = {"q": "red petals"}
QRELS = {"q": {"red": 1}}
VECTORS = {"red": [1, 0], "blue": [-1, 0], "green": [0, 1]}


def tables(*, corpus=CORPUS, query_vectors=None, model=MODEL):
    return (bench.make_embedding_table(corpus, VECTORS, model=model),
            bench.make_embedding_table(QUERIES, query_vectors or {"q": [1, 0]}, model=model))


def run(*, corpus=CORPUS, qrels=QRELS, query_vectors=None):
    documents, questions = tables(corpus=corpus, query_vectors=query_vectors)
    return bench.run_embeddings(corpus, QUERIES, qrels, documents, questions, k=1)


def test_real_cosine_ranking_and_deterministic_receipt():
    result = run()
    assert result["state"] == "MEASURED"
    assert result["rankings"] == {"q": ["red", "green", "blue"]}
    assert result["aggregate"]["ndcg@1"] == 1
    assert result["aggregate"]["recall@1"] == 1
    assert result == run()
    assert result["scope"] == "offline_embedding_ranking"
    assert result["inference_provenance"] == "UNVERIFIED_CALLER_ASSERTION"
    assert result["production_authorized"] is False
    assert result["authentication"] == "UNSIGNED_HONEST"


def test_bad_ranking_really_reduces_metrics_and_keeps_denominator():
    good, poor = run(), run(query_vectors={"q": [-1, 0]})
    assert poor["rankings"]["q"] == ["blue", "green", "red"]
    assert poor["aggregate"]["ndcg@1"] == 0
    assert poor["aggregate"]["mrr"] == 0.3333
    comparison = bench.compare_embeddings([good, poor])
    assert comparison["state"] == "MEASURED"
    assert comparison["winner_run_id"] == good["run_id"]
    assert comparison["production_authorized"] is False
    outside = run(qrels={"q": {"missing": 1}})
    assert outside["state"] == "MEASURED"
    assert outside["aggregate"]["recall@1"] == 0


def test_tie_order_is_original_corpus_order_and_is_bound():
    vectors = dict.fromkeys(CORPUS, [1, 0])
    a = bench.make_embedding_table(CORPUS, vectors, model=MODEL)
    b = bench.make_embedding_table(QUERIES, {"q": [1, 0]}, model=MODEL)
    result = bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b, k=1)
    assert result["rankings"]["q"] == list(CORPUS)
    reordered = dict(reversed(list(CORPUS.items())))
    assert bench.input_sha256(reordered) != bench.input_sha256(CORPUS)
    assert bench.run_embeddings(reordered, QUERIES, QRELS, a, b)["state"] == "INVALID"


@pytest.mark.parametrize("row", [[0, 0], [True, 0], [float("nan"), 0],
                                  [float("inf"), 0], [1], ["1", "0"], [10**400, 1]])
def test_invalid_vectors_rejected(row):
    with pytest.raises(ValueError):
        bench.make_embedding_table({"d": "text"}, {"d": row}, model=MODEL)


def test_finite_extreme_vectors_do_not_overflow_or_underflow():
    for scale in (1e308, 1e-320):
        a = bench.make_embedding_table(CORPUS, {key: [scale * x, scale * y]
                                               for key, (x, y) in VECTORS.items()}, model=MODEL)
        b = bench.make_embedding_table(QUERIES, {"q": [scale, 0]}, model=MODEL)
        assert bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b, k=1)["aggregate"]["ndcg@1"] == 1


@pytest.mark.parametrize("vectors", [{"red": [1, 0]}, {**VECTORS, "unexpected": [1, 0]}])
def test_every_input_requires_exactly_one_embedding(vectors):
    with pytest.raises(ValueError, match="match every input"):
        bench.make_embedding_table(CORPUS, vectors, model=MODEL)


def test_same_ids_with_changed_text_are_not_interchangeable():
    a, b = tables()
    changed = {**CORPUS, "red": "different bytes"}
    result = bench.run_embeddings(changed, QUERIES, QRELS, a, b)
    assert result["state"] == "INVALID"
    assert "binding" in result["reason"]


def test_comparison_rejects_content_qrels_and_cutoff_changes():
    baseline = run()
    assert bench.compare_embeddings([baseline, baseline])["state"] == "INVALID"
    for changed in (run(corpus={**CORPUS, "red": "changed"}),
                    run(qrels={"q": {"red": 2, "blue": 1}})):
        result = bench.compare_embeddings([baseline, changed])
        assert result["state"] == "INVALID"
        assert "fingerprints differ" in result["reason"]
    a, b = tables()
    other = bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b, k=2)
    assert bench.compare_embeddings([baseline, other])["state"] == "INVALID"


def test_tables_and_receipts_detect_uncoordinated_tampering():
    a, b = tables()
    a["vectors"]["red"] = [-1, 0]
    assert bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b)["state"] == "INVALID"
    result = run()
    result["aggregate"]["ndcg@1"] = 0.123
    assert bench.compare_embeddings([result, run(query_vectors={"q": [-1, 0]})])["state"] == "INVALID"


def test_model_spaces_are_separate_even_when_dimensions_match():
    a, _ = tables()
    other = {**MODEL, "repo_id": "test/other"}
    b = bench.make_embedding_table(QUERIES, {"q": [1, 0]}, model=other)
    result = bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b)
    assert result["state"] == "INVALID"
    assert "model space" in result["reason"]


def test_clipstral_and_ovis_compare_native_dimensions_without_padding():
    runs = []
    for spec in (bench.CLIPSTRAL, bench.OVIS):
        dim = spec["dimensions"]
        docs = {key: row + [0] * (dim - 2) for key, row in VECTORS.items()}
        a = bench.make_embedding_table(CORPUS, docs, model=spec,
                                      producer={"kind": "synthetic_test_only"})
        b = bench.make_embedding_table(QUERIES, {"q": [1, 0] + [0] * (dim - 2)}, model=spec)
        runs.append(bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b, k=1))
    result = bench.compare_embeddings(runs)
    assert result["state"] == "MEASURED"
    assert result["inference_provenance"] == "UNVERIFIED_CALLER_ASSERTION"
    bad = {**bench.OVIS, "dimensions": 1024}
    with pytest.raises(ValueError, match="native dimensions"):
        bench.make_embedding_table({"d": "text"}, {"d": [1] * 1024}, model=bad)


@pytest.mark.parametrize("bad", ["main", "a" * 39, "g" * 40])
def test_full_immutable_revision_required(bad):
    with pytest.raises(ValueError):
        bench.make_embedding_table({"d": "text"}, {"d": [1, 0]}, model={**MODEL, "revision": bad})


def test_row_and_work_budgets_before_scoring(monkeypatch):
    with pytest.raises(ValueError, match="rows"):
        bench.make_embedding_table({str(i): "a" for i in range(bench.MAX_ROWS + 1)}, {}, model=MODEL)
    a, b = tables()
    monkeypatch.setattr(bench, "MAX_SCORE_COMPONENTS", 1)
    assert bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b)["state"] == "INVALID"


def test_qrels_coverage_and_positive_cutoff_required():
    a, b = tables()
    for bad in ({}, {"q": {}}, {"q": {"red": 1}, "extra": {"red": 1}}):
        assert bench.run_embeddings(CORPUS, QUERIES, bad, a, b)["state"] == "INVALID"
    for bad in (0, True, 1.5):
        assert bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b, k=bad)["state"] == "INVALID"


def test_caller_provenance_never_becomes_inference_authentication():
    a, b = tables()
    a = bench.make_embedding_table(CORPUS, VECTORS, model=MODEL,
                                  producer={"signed": True, "quality": "production"})
    result = bench.run_embeddings(CORPUS, QUERIES, QRELS, a, b)
    assert result["production_authorized"] is False
    assert result["inference_provenance"] == "UNVERIFIED_CALLER_ASSERTION"


def test_cli_evaluates_actual_supplied_vectors(tmp_path, capsys):
    a, b = tables()
    fixtures = {"fixture.json": {"corpus": CORPUS, "queries": QUERIES, "qrels": QRELS, "k": 1},
                "corpus.json": a, "queries.json": b}
    for name, value in fixtures.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    assert bench.main(["--fixture", str(tmp_path / "fixture.json"),
                       "--corpus-embeddings", str(tmp_path / "corpus.json"),
                       "--query-embeddings", str(tmp_path / "queries.json")]) == 0
    assert json.loads(capsys.readouterr().out) == run()


@pytest.mark.parametrize("payload", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'])
def test_json_reader_rejects_ambiguous_and_nonfinite_inputs(tmp_path, payload):
    path = tmp_path / "input.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        bench._read_json(path)
