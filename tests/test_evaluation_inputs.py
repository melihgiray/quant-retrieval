from quant_retrieval.eval.inputs import prepare_evaluation
from tests.test_harness import KeywordRetriever, evaluate_retriever, small_dataset


def test_preparation_matches_live_evaluation_without_needing_a_retriever():
    tables = small_dataset()
    inputs = prepare_evaluation(*tables, split="val")
    assert inputs.document_ids == [1, 2, 3]
    assert inputs.queries["question_id"].tolist() == [10, 20]
    assert inputs.judgements == {10: {1: 2}, 20: {3: 2}}
    result = evaluate_retriever(KeywordRetriever(), *tables)
    assert inputs.fingerprints == result["dataset_sha256"]
