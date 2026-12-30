"""Check saved development runs against the original evaluation tables."""

import pandas as pd

from quant_retrieval.eval.audit import SCORE_ROUNDING_TOLERANCE, audit_result
from quant_retrieval.eval.diagnostics import ranking_diagnostics
from quant_retrieval.eval.inputs import EvaluationInputs, prepare_evaluation
from quant_retrieval.eval.metrics import METRIC_NAMES, mean_metrics, per_query_metrics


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


def _verify_diagnostics(record, rankings, judgements):
    for question, ranking in rankings.items():
        saved = record["diagnostics"][str(question)]
        expected = ranking_diagnostics({question: ranking}, judgements, saved["cutoff"])[question]
        for name, value in expected.items():
            if saved.get(name) != value:
                raise ValueError(f"replayed diagnostic {name} disagrees for question {question}")


def verify_dataset(
    record: dict, corpus: pd.DataFrame, queries: pd.DataFrame, qrels: pd.DataFrame
) -> dict:
    """Check the input tables and replay scoring whenever rankings are available."""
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
        rankings = {int(key): row for key, row in record["rankings"].items()}
        scores = per_query_metrics(rankings, inputs.judgements)
        maxima = dict.fromkeys(METRIC_NAMES, 0.0)
        for question, row in scores.items():
            for name, value in row.items():
                error = abs(record["per_query"][str(question)][name] - value)
                if error > SCORE_ROUNDING_TOLERANCE:
                    raise ValueError(f"replayed {name} disagrees for question {question}")
                maxima[name] = max(maxima[name], error)
        means = mean_metrics(scores)
        for name, value in means.items():
            if abs(record["metrics"][name] - value) > SCORE_ROUNDING_TOLERANCE:
                raise ValueError(f"replayed aggregate {name} disagrees with the saved mean")
        report["scope"] = "saved_ranking_replay"
        report["relevance_recomputed"] = True
        report["replay"] = {
            "queries": len(scores),
            "metrics": means,
            "max_query_error": maxima,
            "retriever_rerun": False,
            "diagnostics_verified": False,
        }
        if report["diagnostics"]["recorded"]:
            _verify_diagnostics(record, rankings, inputs.judgements)
            report["replay"]["diagnostics_verified"] = True
    return report
