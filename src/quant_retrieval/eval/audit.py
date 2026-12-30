"""Audit saved evaluation evidence without loading data or model runtimes."""

import math
import re
from collections import Counter
from datetime import datetime

from quant_retrieval.eval.analysis import validate_diagnostic
from quant_retrieval.eval.metrics import METRIC_NAMES

SCORE_ROUNDING_TOLERANCE = 1e-6


def validated_scores(record: dict) -> dict[int, dict[str, float]]:
    if not isinstance(record, dict):
        raise ValueError("evaluation record must be an object")
    scores = record.get("per_query")
    if not isinstance(scores, dict) or not scores:
        raise ValueError("evaluation needs nonempty per-query scores")
    checked = {}
    for key, row in scores.items():
        if (
            not isinstance(key, str)
            or not key.isascii()
            or not key.isdecimal()
            or not 0 < int(key) < 2**63
            or str(int(key)) != key
        ):
            raise ValueError("evaluation question IDs must be canonical positive int64 strings")
        if not isinstance(row, dict) or set(row) != set(METRIC_NAMES):
            raise ValueError("every query must contain exactly the supported metrics")
        if any(
            type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
            for value in row.values()
        ):
            raise ValueError("evaluation scores must be finite numbers between zero and one")
        if row["recall_at_10"] > row["recall_at_100"] + SCORE_ROUNDING_TOLERANCE:
            raise ValueError("Recall@10 cannot exceed Recall@100 for the same ranking")
        if (row["mrr_at_10"] == 0) != (row["ndcg_at_10"] == 0):
            raise ValueError("strict MRR and nDCG must agree on whether the top ten contain a hit")
        checked[int(key)] = {name: float(row[name]) for name in METRIC_NAMES}
    return dict(sorted(checked.items()))


def audit_metrics(record: dict) -> dict:
    scores = validated_scores(record)
    saved = record.get("metrics")
    if not isinstance(saved, dict) or set(saved) != set(METRIC_NAMES):
        raise ValueError("aggregate metrics must contain exactly the supported metrics")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
        for value in saved.values()
    ):
        raise ValueError("aggregate metrics must be finite numbers between zero and one")
    recomputed = {
        name: math.fsum(row[name] for row in scores.values()) / len(scores) for name in METRIC_NAMES
    }
    errors = {name: abs(saved[name] - recomputed[name]) for name in METRIC_NAMES}
    if any(error > SCORE_ROUNDING_TOLERANCE for error in errors.values()):
        raise ValueError("aggregate metrics disagree with saved per-query scores")
    return {
        "recomputed": recomputed,
        "absolute_error": errors,
        "serialization_tolerance": SCORE_ROUNDING_TOLERANCE,
    }


def audit_protocol(record: dict) -> dict:
    scores = validated_scores(record)
    if record.get("split") not in ("train", "val"):
        raise ValueError("offline development audits accept only train or val runs")
    for name in ("run_name", "retriever"):
        if not isinstance(record.get(name), str) or not record[name].strip():
            raise ValueError(f"evaluation {name} must be a nonempty string")
    counts = record.get("counts")
    if not isinstance(counts, dict):
        raise ValueError("evaluation counts must be an object")
    for name in ("queries", "corpus_documents", "max_results"):
        if type(counts.get(name)) is not int or counts[name] < 1:
            raise ValueError(f"evaluation {name} must be a positive integer")
    if counts["queries"] != len(scores):
        raise ValueError("evaluation query count differs from score coverage")
    if counts["max_results"] < 100:
        raise ValueError("Recall@100 requires a retrieval depth of at least 100")
    config = record.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("saved evaluation config must be an object")
    for name in ("split", "retriever", "run_name", "max_results"):
        expected = counts[name] if name == "max_results" else record[name]
        if name in config and (
            type(config[name]) is not type(expected) or config[name] != expected
        ):
            raise ValueError(f"saved config {name} disagrees with the evaluation protocol")
    if record.get("test_split_authorized", False) is not False:
        raise ValueError("development runs cannot carry held-out test authorization")
    return {
        "split": record["split"],
        "run_name": record["run_name"],
        "retriever": record["retriever"],
        "counts": dict(counts),
    }


def audit_provenance(record: dict) -> dict:
    hashes = record.get("dataset_sha256")
    if hashes is not None and (
        not isinstance(hashes, dict)
        or set(hashes) != {"corpus", "queries", "qrels"}
        or any(
            not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
            for value in hashes.values()
        )
    ):
        raise ValueError("dataset fingerprints must contain all three SHA-256 identities")
    commit = record.get("commit")
    if commit is not None and (
        not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{7,40}", commit) is None
    ):
        raise ValueError("evaluation commit must be a hexadecimal revision")
    created = record.get("created_at")
    if created is not None:
        try:
            if not isinstance(created, str) or datetime.fromisoformat(created).utcoffset() is None:
                raise ValueError("missing timezone")
        except ValueError as error:
            raise ValueError("evaluation creation time must include an ISO timezone") from error
    return {
        "dataset_sha256": None if hashes is None else dict(hashes),
        "dataset_identity_recorded": hashes is not None,
        "commit": commit,
        "created_at": created,
        "original_data_reloaded": False,
    }


def audit_diagnostics(record: dict) -> dict:
    protocol = audit_protocol(record)
    scores = validated_scores(record)
    details = record.get("diagnostics")
    if details is None or details == {}:
        return {"recorded": False}
    if not isinstance(details, dict) or set(details) != set(record["per_query"]):
        raise ValueError("diagnostics must cover exactly the scored questions")
    counts = protocol["counts"]
    for key, detail in details.items():
        validate_diagnostic(detail)
        if (
            detail["returned"] > min(counts["max_results"], counts["corpus_documents"])
            or detail["primary_labels"] > counts["corpus_documents"]
        ):
            raise ValueError("diagnostic counts exceed the evaluation corpus or depth")
        first = detail["first_primary_rank"]
        expected_mrr = 1 / first if first is not None and first <= 10 else 0.0
        row = scores[int(key)]
        if abs(row["mrr_at_10"] - expected_mrr) > SCORE_ROUNDING_TOLERANCE:
            raise ValueError("saved MRR disagrees with the diagnostic first-primary rank")
        if detail["returned"] <= 100:
            labels = detail["primary_labels"]
            recall = detail["primary_retrieved"] / labels if labels else 0.0
            if abs(row["recall_at_100"] - recall) > SCORE_ROUNDING_TOLERANCE:
                raise ValueError("saved Recall@100 disagrees with diagnostic primary counts")
    statuses = Counter(row["status"] for row in details.values())
    return {
        "recorded": True,
        "queries": len(details),
        "status_counts": dict(sorted(statuses.items())),
    }


def audit_rankings(record: dict) -> dict:
    counts = audit_protocol(record)["counts"]
    rankings = record.get("rankings")
    if rankings is None:
        return {"recorded": False}
    if not isinstance(rankings, dict) or set(rankings) != set(record["per_query"]):
        raise ValueError("rankings must cover exactly the scored questions")
    diagnostic_report = audit_diagnostics(record)
    lengths = []
    for key, ranking in rankings.items():
        if (
            not isinstance(ranking, list)
            or any(type(value) is not int or not 0 < value < 2**63 for value in ranking)
            or len(set(ranking)) != len(ranking)
        ):
            raise ValueError("saved rankings need unique positive int64 answer IDs")
        if len(ranking) > min(counts["max_results"], counts["corpus_documents"]):
            raise ValueError("saved ranking length exceeds corpus size or retrieval depth")
        if not ranking and any(value != 0 for value in record["per_query"][key].values()):
            raise ValueError("empty saved rankings cannot have positive retrieval metrics")
        if diagnostic_report["recorded"] and len(ranking) != record["diagnostics"][key]["returned"]:
            raise ValueError("saved ranking length disagrees with diagnostics")
        lengths.append(len(ranking))
    return {
        "recorded": True,
        "queries": len(rankings),
        "minimum_returned": min(lengths),
        "maximum_returned": max(lengths),
        "corpus_membership_verified": False,
    }


def audit_timing(record: dict) -> dict:
    timing = record.get("timing")
    if timing is None:
        return {"recorded": False}
    fields = (
        "index_seconds",
        "search_total_seconds",
        "search_ms_per_query_p50",
        "search_ms_per_query_p95",
    )
    if not isinstance(timing, dict) or not set(fields) <= set(timing):
        raise ValueError("timing summary is missing required fields")
    if any(
        type(timing[name]) not in (int, float)
        or not math.isfinite(timing[name])
        or timing[name] < 0
        for name in fields
    ):
        raise ValueError("timing values must be finite nonnegative numbers")
    if timing["search_ms_per_query_p95"] < timing["search_ms_per_query_p50"]:
        raise ValueError("saved p95 timing cannot be below p50")
    return {
        "recorded": True,
        "reported": {name: timing[name] for name in fields},
        "percentiles_recomputed": False,
    }


def audit_result(record: dict) -> dict:
    protocol = audit_protocol(record)
    return {
        "schema_version": 1,
        "scope": "saved_evaluation_consistency",
        "protocol": protocol,
        "metrics": audit_metrics(record),
        "provenance": audit_provenance(record),
        "diagnostics": audit_diagnostics(record),
        "rankings": audit_rankings(record),
        "timing": audit_timing(record),
        "relevance_recomputed": False,
        "interpretation": "Checks saved evidence, not model quality or statistical significance.",
    }
