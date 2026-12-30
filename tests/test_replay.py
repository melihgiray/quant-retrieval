from copy import deepcopy

import pytest

from quant_retrieval.eval.harness import evaluate_retriever
from quant_retrieval.eval.replay import verify_dataset
from quant_retrieval.eval.results import build_result_record
from tests.test_harness import KeywordRetriever, small_dataset


def saved_fixture(*, rankings=True):
    tables = small_dataset()
    evaluation = evaluate_retriever(KeywordRetriever(), *tables)
    record = build_result_record(
        "fixture", "keyword", "val", {}, evaluation, commit="abc1234", include_rankings=rankings
    )
    return record, tables


def test_dataset_check_needs_no_rankings_and_does_not_claim_to_rescore():
    record, tables = saved_fixture(rankings=False)
    original = deepcopy(record)
    report = verify_dataset(record, *tables)
    assert report["provenance"]["dataset_identity_matched"] is True
    assert report["provenance"]["original_data_reloaded"] is True
    assert report["relevance_recomputed"] is False
    assert record == original


@pytest.mark.parametrize("index,name", [(0, "corpus"), (1, "queries"), (2, "qrels")])
def test_dataset_verification_checks_ordered_fingerprints(index, name):
    record, tables = saved_fixture()
    changed = list(tables)
    changed[index] = changed[index].iloc[::-1]
    with pytest.raises(ValueError, match=f"{name} fingerprint"):
        verify_dataset(record, *changed)


def test_dataset_verification_refuses_legacy_or_held_out_records():
    record, tables = saved_fixture()
    with pytest.raises(ValueError, match="recorded fingerprints"):
        verify_dataset({**record, "dataset_sha256": None}, *tables)
    with pytest.raises(ValueError, match="train or val"):
        verify_dataset({**record, "split": "test"}, None, None, None)


def test_matching_hashes_do_not_excuse_incorrect_counts_or_score_keys():
    record, tables = saved_fixture(rankings=False)
    record["counts"]["corpus_documents"] = 4
    with pytest.raises(ValueError, match="corpus size"):
        verify_dataset(record, *tables)
    record["counts"]["corpus_documents"] = 3
    for field in ("per_query", "diagnostics"):
        record[field]["99"] = record[field].pop("10")
    with pytest.raises(ValueError, match="scored query IDs"):
        verify_dataset(record, *tables)
