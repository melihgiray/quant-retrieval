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


def test_verified_corpus_checks_membership_beyond_ranking_lengths():
    record, tables = saved_fixture()
    report = verify_dataset(record, *tables)
    assert report["rankings"]["corpus_membership_verified"] is True
    assert report["diagnostics"]["primary_labels_verified"] is True
    record["rankings"]["10"][-1] = 99
    with pytest.raises(ValueError, match="question 10 ranks answer 99"):
        verify_dataset(record, *tables)


def test_verified_primary_counts_do_not_depend_on_saved_rankings():
    record, tables = saved_fixture(rankings=False)
    record["diagnostics"]["10"]["primary_labels"] = 2
    for name in ("recall_at_10", "recall_at_100"):
        record["per_query"]["10"][name] = 0.5
        record["metrics"][name] = 0.75
    with pytest.raises(ValueError, match="primary label count differs for question 10"):
        verify_dataset(record, *tables)


def test_replay_recomputes_all_scores_without_running_search():
    record, tables = saved_fixture()
    report = verify_dataset(record, *tables)
    assert report["relevance_recomputed"] is True
    assert report["replay"]["metrics"] == record["metrics"]
    assert report["replay"]["retriever_rerun"] is False
    assert set(report["replay"]["max_query_error"].values()) == {0.0}


def test_replay_rejects_a_valid_but_reordered_ranking():
    record, tables = saved_fixture()
    record["rankings"]["10"].reverse()
    with pytest.raises(ValueError, match="replayed ndcg_at_10 disagrees for question 10"):
        verify_dataset(record, *tables)


def test_replay_catches_consistent_but_incorrect_graded_scores():
    record, tables = saved_fixture()
    record["per_query"]["20"]["graded_ndcg_at_10"] = 0.8
    record["metrics"]["graded_ndcg_at_10"] = 0.9
    with pytest.raises(ValueError, match="graded_ndcg_at_10 disagrees for question 20"):
        verify_dataset(record, *tables)


def test_replay_compares_aggregates_directly_not_only_via_rounded_scores():
    record, tables = saved_fixture()
    for row in record["per_query"].values():
        row["graded_ndcg_at_10"] -= 0.0000004
    record["metrics"]["graded_ndcg_at_10"] -= 0.0000012
    with pytest.raises(ValueError, match="replayed aggregate graded_ndcg_at_10"):
        verify_dataset(record, *tables)


def test_replay_distinguishes_sibling_answers_from_unjudged_ones():
    record, tables = saved_fixture()
    detail = record["diagnostics"]["10"]
    detail["sibling_retrieved"] += 1
    detail["unjudged_retrieved"] -= 1
    with pytest.raises(ValueError, match="diagnostic sibling_retrieved disagrees for question 10"):
        verify_dataset(record, *tables)


def test_replay_checks_diagnostics_when_available_without_requiring_them():
    record, tables = saved_fixture()
    record["diagnostics"]["10"]["cutoff"] = 1
    assert verify_dataset(record, *tables)["replay"]["diagnostics_verified"] is True
    del record["diagnostics"]
    report = verify_dataset(record, *tables)
    assert report["relevance_recomputed"] is True
    assert report["replay"]["diagnostics_verified"] is False
