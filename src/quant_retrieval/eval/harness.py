"""Run a retriever against a complete corpus and score its rankings."""

from __future__ import annotations

import time
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from quant_retrieval.eval.diagnostics import ranking_diagnostics
from quant_retrieval.eval.inputs import prepare_evaluation
from quant_retrieval.eval.metrics import aggregate_metrics, per_query_metrics
from quant_retrieval.retrieval.base import Retriever


def evaluate_retriever(
    retriever: Retriever,
    corpus: pd.DataFrame,
    queries: pd.DataFrame,
    qrels: pd.DataFrame,
    *,
    split: str = "val",
    max_results: int = 100,
) -> dict[str, Any]:
    """Index the full corpus, retrieve one ranking per query, and score it."""
    if isinstance(max_results, bool) or not isinstance(max_results, Integral):
        raise ValueError("max_results must be an integer")
    if max_results < 100:
        raise ValueError("max_results must be at least 100 for Recall@100")
    max_results = int(max_results)
    inputs = prepare_evaluation(corpus, queries, qrels, split=split)
    document_id_set = set(inputs.document_ids)
    index_started = time.perf_counter()
    retriever.index(inputs.document_ids, inputs.document_texts)
    index_seconds = time.perf_counter() - index_started

    rankings: dict[int, list[int]] = {}
    latencies_ms: list[float] = []
    for row in inputs.queries.itertuples(index=False):
        search_started = time.perf_counter()
        results = retriever.search(row.text, max_results)
        latencies_ms.append((time.perf_counter() - search_started) * 1000)
        if len(results) > max_results:
            raise ValueError("retriever returned more results than requested")
        if any(
            isinstance(result.score, bool)
            or not isinstance(result.score, Real)
            or not np.isfinite(result.score)
            for result in results
        ):
            raise ValueError("retriever returned non-finite or non-numeric scores")
        if any(
            left.score < right.score
            for left, right in zip(results, results[1:], strict=False)
        ):
            raise ValueError("retriever results must be ordered by descending score")
        if any(
            isinstance(result.document_id, bool)
            or not isinstance(result.document_id, Integral)
            or not 0 < int(result.document_id) < 2**63
            for result in results
        ):
            raise ValueError("retriever document IDs must be positive integers")
        ranking = [int(result.document_id) for result in results]
        if len(set(ranking)) != len(ranking):
            raise ValueError("retriever returned duplicate document IDs")
        unknown = [
            document_id for document_id in ranking if document_id not in document_id_set
        ]
        if unknown:
            raise ValueError(f"retriever returned unknown document IDs: {unknown[:5]}")
        rankings[int(row.question_id)] = ranking

    return {
        "dataset_sha256": inputs.fingerprints,
        "metrics": aggregate_metrics(rankings, inputs.judgements),
        "per_query": per_query_metrics(rankings, inputs.judgements),
        "timing": {
            "index_seconds": index_seconds,
            "search_total_seconds": sum(latencies_ms) / 1000,
            "search_ms_per_query_p50": float(np.percentile(latencies_ms, 50)),
            "search_ms_per_query_p95": float(np.percentile(latencies_ms, 95)),
        },
        "counts": {
            "corpus_documents": len(corpus),
            "queries": len(inputs.queries),
            "max_results": max_results,
        },
        "rankings": rankings,
        "diagnostics": ranking_diagnostics(rankings, inputs.judgements),
    }
