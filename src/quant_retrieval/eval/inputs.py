"""Prepare the exact corpus, queries and judgements for scoring or replay."""

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from quant_retrieval.eval.fingerprints import dataset_fingerprints


@dataclass(frozen=True)
class EvaluationInputs:
    document_ids: list[int]
    document_texts: list[str]
    queries: pd.DataFrame
    judgements: dict[int, dict[int, int]]
    fingerprints: dict[str, str]


def _require_columns(frame: pd.DataFrame, name: str, required: set[str]) -> None:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError(f"{name} must be a DataFrame with unique columns")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def _require_ids(ids: pd.Series, name: str) -> None:
    if (
        not pd.api.types.is_integer_dtype(ids.dtype)
        or ids.isna().any()
        or (ids <= 0).any()
        or (not ids.empty and int(ids.max()) >= 2**63)
    ):
        raise ValueError(f"{name} must be positive integers in the signed int64 range")


def prepare_evaluation(
    corpus: pd.DataFrame, queries: pd.DataFrame, qrels: pd.DataFrame, *, split: str
) -> EvaluationInputs:
    """Validate and select tables without building an index or running a search."""
    _require_columns(corpus, "corpus", {"answer_id", "text"})
    _require_columns(queries, "queries", {"question_id", "text", "split"})
    _require_columns(qrels, "qrels", {"question_id", "answer_id", "grade"})
    if corpus.empty:
        raise ValueError("corpus must contain at least one document")
    if not isinstance(split, str) or split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    if not queries["split"].isin(("train", "val", "test")).all():
        raise ValueError("query rows must have a train, val or test split")
    selected = queries["split"] == split
    selected_queries = queries.loc[selected]
    if selected_queries.empty:
        raise ValueError(f"split {split!r} contains no queries")
    _require_ids(selected_queries["question_id"], "query IDs")
    if not all(isinstance(text, str) and text.strip() for text in selected_queries["text"]):
        raise ValueError("query texts must be nonempty strings")
    if selected_queries["question_id"].duplicated().any():
        raise ValueError(f"split {split!r} contains duplicate question IDs")
    if queries.loc[~selected, "question_id"].isin(selected_queries["question_id"]).any():
        raise ValueError("selected question IDs cannot occur in another split")
    _require_ids(corpus["answer_id"], "corpus answer IDs")
    if corpus["answer_id"].duplicated().any():
        raise ValueError("corpus contains duplicate answer IDs")
    if not all(isinstance(text, str) and text.strip() for text in corpus["text"]):
        raise ValueError("corpus texts must be nonempty strings")
    selected_ids = set(selected_queries["question_id"])
    _require_ids(qrels["question_id"], "qrel question IDs")
    _require_ids(qrels["answer_id"], "qrel answer IDs")
    selected_qrels = qrels[qrels["question_id"].isin(selected_ids)]
    if (
        not pd.api.types.is_integer_dtype(qrels["grade"].dtype)
        or qrels["grade"].isna().any()
        or not qrels["grade"].isin([1, 2]).all()
    ):
        raise ValueError("qrel grades must be integers in {1, 2}")
    if selected_qrels.duplicated(["question_id", "answer_id"]).any():
        raise ValueError("qrels contain duplicate question and answer pairs")
    qrel_map: dict[int, dict[int, int]] = defaultdict(dict)
    for row in selected_qrels.itertuples(index=False):
        qrel_map[int(row.question_id)][int(row.answer_id)] = int(row.grade)
    if set(qrel_map) != selected_ids:
        missing = sorted(selected_ids - set(qrel_map))[:5]
        raise ValueError(f"queries have no relevance judgements: {missing}")

    document_ids = corpus["answer_id"].astype(int).tolist()
    document_id_set = set(document_ids)
    unknown_qrel_ids = sorted(set(selected_qrels["answer_id"]) - document_id_set)
    if unknown_qrel_ids:
        raise ValueError(f"qrels reference unknown answer IDs: {unknown_qrel_ids[:5]}")
    document_texts = corpus["text"].tolist()
    fingerprints = dataset_fingerprints(corpus, selected_queries, selected_qrels)
    return EvaluationInputs(
        document_ids, document_texts, selected_queries, dict(qrel_map), fingerprints
    )
