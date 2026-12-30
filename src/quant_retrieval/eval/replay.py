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
    _verified_inputs(record, report, corpus, queries, qrels)
    report["scope"] = "verified_evaluation_inputs"
    report["provenance"].update(original_data_reloaded=True, dataset_identity_matched=True)
    return report
