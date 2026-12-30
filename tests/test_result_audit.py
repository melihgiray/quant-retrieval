from copy import deepcopy

import pytest

from quant_retrieval.eval.audit import (
    audit_diagnostics,
    audit_metrics,
    audit_protocol,
    audit_provenance,
    audit_rankings,
    audit_timing,
    validated_scores,
)
from quant_retrieval.eval.diagnostics import ranking_diagnostics
from quant_retrieval.eval.metrics import METRIC_NAMES, aggregate_metrics, per_query_metrics


def result_record():
    return {
        "run_name": "fixture",
        "retriever": "bm25",
        "split": "val",
        "per_query": {
            "20": dict.fromkeys(METRIC_NAMES, 0.6),
            "10": dict.fromkeys(METRIC_NAMES, 0.2),
        },
        "metrics": dict.fromkeys(METRIC_NAMES, 0.4),
        "counts": {"queries": 2, "corpus_documents": 100, "max_results": 100},
    }


def test_score_audit_returns_sorted_independent_rows():
    record = result_record()
    before = deepcopy(record)
    scores = validated_scores(record)
    assert list(scores) == [10, 20]
    scores[10]["ndcg_at_10"] = 0
    assert record == before


@pytest.mark.parametrize("value", [None, True, float("nan"), float("inf"), -1, 2])
def test_score_audit_rejects_invalid_values(value):
    record = result_record()
    record["per_query"]["10"]["ndcg_at_10"] = value
    with pytest.raises(ValueError, match="finite numbers"):
        validated_scores(record)


def test_score_audit_requires_the_complete_metric_contract():
    record = result_record()
    del record["per_query"]["20"]["recall_at_100"]
    with pytest.raises(ValueError, match="exactly the supported metrics"):
        validated_scores(record)


def test_score_audit_checks_recall_across_cutoffs():
    record = result_record()
    record["per_query"]["10"]["recall_at_100"] = 0.1
    with pytest.raises(ValueError, match="Recall@10 cannot exceed"):
        validated_scores(record)


@pytest.mark.parametrize("metric", ["mrr_at_10", "ndcg_at_10"])
def test_strict_top_ten_metrics_must_agree_on_hit_presence(metric):
    record = result_record()
    record["per_query"]["10"][metric] = 0
    with pytest.raises(ValueError, match="agree on whether"):
        validated_scores(record)


def test_metric_audit_recomputes_means_and_tolerates_serialization_rounding():
    record = result_record()
    record["metrics"]["mrr_at_10"] += 0.0000004
    result = audit_metrics(record)
    assert result["recomputed"]["mrr_at_10"] == pytest.approx(0.4)
    assert result["absolute_error"]["mrr_at_10"] == pytest.approx(0.0000004)
    record["metrics"]["mrr_at_10"] = 0.5
    with pytest.raises(ValueError, match="disagree"):
        audit_metrics(record)


@pytest.mark.parametrize("value", [True, None, float("nan"), -1])
def test_metric_audit_rejects_invalid_aggregates(value):
    record = result_record()
    record["metrics"]["ndcg_at_10"] = value
    with pytest.raises(ValueError, match="aggregate metrics must be finite"):
        audit_metrics(record)


@pytest.mark.parametrize(
    "name,value", [("queries", True), ("queries", 3), ("corpus_documents", 0), ("max_results", 10)]
)
def test_protocol_audit_rejects_counts_incompatible_with_metrics(name, value):
    record = result_record()
    record["counts"][name] = value
    with pytest.raises(ValueError):
        audit_protocol(record)


def test_protocol_audit_rejects_held_out_runs_and_preserves_inputs():
    record = result_record()
    assert audit_protocol(record)["counts"] == record["counts"]
    record["split"] = "test"
    with pytest.raises(ValueError, match="train or val"):
        audit_protocol(record)


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "test"),
        ("run_name", "other"),
        ("retriever", "dense"),
        ("max_results", 101),
        ("max_results", 100.0),
    ],
)
def test_protocol_checks_saved_config_against_reported_conditions(field, value):
    record = result_record()
    record["config"] = {field: value}
    with pytest.raises(ValueError, match=f"config {field} disagrees"):
        audit_protocol(record)


def test_protocol_allows_partial_legacy_configs_but_not_held_out_authorization():
    record = result_record()
    record["config"] = {"split": "val", "max_results": 100}
    record["test_split_authorized"] = False
    assert audit_protocol(record)["split"] == "val"
    record["test_split_authorized"] = True
    with pytest.raises(ValueError, match="held-out test authorization"):
        audit_protocol(record)


def test_provenance_audit_distinguishes_recorded_identity_from_reloaded_data():
    record = result_record()
    assert audit_provenance(record)["dataset_identity_recorded"] is False
    record["dataset_sha256"] = dict.fromkeys(("corpus", "queries", "qrels"), "a" * 64)
    record["created_at"] = "2026-10-21T12:00:00+00:00"
    report = audit_provenance(record)
    assert report["dataset_identity_recorded"] is True
    assert report["original_data_reloaded"] is False


@pytest.mark.parametrize(
    "key,value",
    [
        ("dataset_sha256", {}),
        ("commit", "main"),
        ("created_at", "2026-10-21T12:00:00"),
        ("created_at", 17),
        ("created_at", "yesterday"),
    ],
)
def test_provenance_audit_rejects_malformed_evidence(key, value):
    record = {**result_record(), key: value}
    with pytest.raises(ValueError):
        audit_provenance(record)


def diagnostic_record():
    rankings, qrels = {10: [9, 1], 20: [2, 9]}, {10: {1: 2}, 20: {2: 2}}
    return {
        **result_record(),
        "metrics": aggregate_metrics(rankings, qrels),
        "per_query": {str(key): row for key, row in per_query_metrics(rankings, qrels).items()},
        "diagnostics": {str(key): row for key, row in ranking_diagnostics(rankings, qrels).items()},
        "rankings": {str(key): row for key, row in rankings.items()},
    }


def test_diagnostic_audit_cross_checks_metrics_and_reports_missing_evidence():
    assert audit_diagnostics(result_record()) == {"recorded": False}
    record = diagnostic_record()
    assert audit_diagnostics(record)["status_counts"] == {"top_k": 2}
    record["per_query"]["10"]["mrr_at_10"] = 0.3
    with pytest.raises(ValueError, match="MRR disagrees"):
        audit_diagnostics(record)


def test_diagnostic_audit_checks_primary_recall_counts():
    record = diagnostic_record()
    record["per_query"]["10"]["recall_at_10"] = 0.5
    record["per_query"]["10"]["recall_at_100"] = 0.5
    with pytest.raises(ValueError, match="Recall@100 disagrees"):
        audit_diagnostics(record)


def test_ranking_audit_reports_structure_without_claiming_corpus_membership():
    assert audit_rankings(result_record()) == {"recorded": False}
    report = audit_rankings(diagnostic_record())
    assert report["minimum_returned"] == report["maximum_returned"] == 2
    assert report["corpus_membership_verified"] is False


@pytest.mark.parametrize("ranking", [[9, 9], [True, 1], [9], [2**63, 1], "9,1"])
def test_ranking_audit_checks_ids_and_diagnostic_count(ranking):
    record = diagnostic_record()
    record["rankings"]["10"] = ranking
    with pytest.raises(ValueError, match="ranking"):
        audit_rankings(record)


def test_empty_rankings_cannot_support_nonzero_scores_even_without_diagnostics():
    record = result_record()
    record["rankings"] = {"10": [], "20": []}
    with pytest.raises(ValueError, match="empty saved rankings"):
        audit_rankings(record)
    for scores in record["per_query"].values():
        scores.update(dict.fromkeys(scores, 0.0))
    assert audit_rankings(record)["maximum_returned"] == 0


def timing_record():
    return {
        "timing": {
            "index_seconds": 0.1,
            "search_total_seconds": 0.02,
            "search_ms_per_query_p50": 10.0,
            "search_ms_per_query_p95": 12.0,
        }
    }


def test_timing_audit_does_not_claim_to_recompute_missing_raw_samples():
    assert audit_timing({}) == {"recorded": False}
    result = audit_timing(timing_record())
    assert result["recorded"] is True
    assert result["percentiles_recomputed"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("index_seconds", True),
        ("search_total_seconds", float("nan")),
        ("index_seconds", -1),
        ("search_ms_per_query_p95", 9),
    ],
)
def test_timing_audit_rejects_invalid_or_contradictory_summaries(field, value):
    record = timing_record()
    record["timing"][field] = value
    with pytest.raises(ValueError):
        audit_timing(record)
