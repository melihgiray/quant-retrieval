"""Check saved development runs against the original evaluation tables."""

import pandas as pd

from quant_retrieval.eval.audit import audit_result
from quant_retrieval.eval.inputs import EvaluationInputs, prepare_evaluation


def _verified_inputs(record, audit, corpus, queries, qrels) -> EvaluationInputs:
    hashes = audit["provenance"]["dataset_sha256"]
    if hashes is None:
        raise ValueError("dataset verification requires recorded fingerprints")
    protocol = audit["protocol"]
    inputs = prepare_evaluation(corpus, queries, qrels, split=protocol["split"])
    for name, digest in inputs.fingerprints.items():
        if digest != hashes[name]:
            raise ValueError(f"{name} fingerprint differs from the evaluation")
    if len(inputs.document_ids) != protocol["counts"]["corpus_documents"]:
        raise ValueError("corpus size differs from the recorded document count")
    if set(inputs.judgements) != {int(key) for key in record["per_query"]}:
        raise ValueError("scored query IDs differ from the verified questions")
    return inputs


def verify_dataset(
    record: dict, corpus: pd.DataFrame, queries: pd.DataFrame, qrels: pd.DataFrame
) -> dict:
    """Require an exact match for all three ordered evaluation tables."""
    report = audit_result(record)
    inputs = _verified_inputs(record, report, corpus, queries, qrels)
    report["scope"] = "verified_evaluation_inputs"
    report["provenance"].update(original_data_reloaded=True, dataset_identity_matched=True)
    if report["diagnostics"]["recorded"]:
        for question, grades in inputs.judgements.items():
            expected = sum(grade == 2 for grade in grades.values())
            if record["diagnostics"][str(question)]["primary_labels"] != expected:
                raise ValueError(f"primary label count differs for question {question}")
        report["diagnostics"]["primary_labels_verified"] = True
    if report["rankings"]["recorded"]:
        documents = set(inputs.document_ids)
        for key, ranking in record["rankings"].items():
            for answer in ranking:
                if answer not in documents:
                    raise ValueError(f"question {key} ranks answer {answer} outside the corpus")
        report["rankings"]["corpus_membership_verified"] = True
    return report
