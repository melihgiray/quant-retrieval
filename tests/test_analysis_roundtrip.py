import json
import subprocess
import sys

import pandas as pd

from quant_retrieval.eval.harness import evaluate_retriever
from quant_retrieval.eval.results import build_result_record
from tests.test_harness import KeywordRetriever, small_dataset


def test_real_evaluation_record_passes_audit_and_paired_slices_offline(tmp_path):
    corpus, queries, qrels = small_dataset()
    evaluation = evaluate_retriever(KeywordRetriever(), corpus, queries, qrels)
    record = build_result_record(
        "fixture", "keyword", "val", {}, evaluation, commit="abc1234", include_rankings=True
    )
    source, candidate, table = (
        tmp_path / name for name in ("baseline.json", "candidate.json", "queries.parquet")
    )
    source.write_text(json.dumps(record))
    candidate.write_text(json.dumps({**record, "run_name": "same-system"}))
    queries.to_parquet(table)
    audit, slices = tmp_path / "audit.json", tmp_path / "slices.json"
    for module, arguments in [
        ("scripts.audit_run", ["--run", str(source), "--output", str(audit)]),
        (
            "scripts.slice_run",
            [
                "--run",
                str(source),
                "--candidate",
                str(candidate),
                "--queries",
                str(table),
                "--group-by",
                "query_length",
                "--output",
                str(slices),
            ],
        ),
    ]:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import runpy,sys; module=sys.argv.pop(1); "
                "runpy.run_module(module,run_name='__main__'); "
                "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules",
                module,
                *arguments,
            ],
            check=True,
        )
    report = json.loads(slices.read_text())
    assert report["dataset_identity_matched"] is True
    assert report["queries"] == evaluation["counts"]["queries"]
    assert sum(row["queries"] for row in report["groups"]) == report["queries"]
    assert report["ranking_overlap"]["mean_jaccard"] == 1
    assert all(all(value == 0 for value in row["delta"].values()) for row in report["groups"])
    assert json.loads(audit.read_text())["provenance"]["dataset_identity_recorded"] is True


def test_required_replay_handles_rounding_and_rejects_changed_labels_offline(tmp_path):
    corpus, queries, qrels = small_dataset()
    # Both validation queries retrieve their primary answer after a distractor.
    queries.loc[0, "text"] = "gamma"
    queries.loc[1, "text"] = "delta"
    qrels = pd.concat(
        [qrels, pd.DataFrame({"question_id": [10], "answer_id": [2], "grade": [1]})],
        ignore_index=True,
    )
    evaluation = evaluate_retriever(KeywordRetriever(), corpus, queries, qrels)
    record = build_result_record(
        "fixture", "keyword", "val", {}, evaluation, commit="abc1234", include_rankings=True
    )
    source = tmp_path / "run.json"
    source.write_text(json.dumps(record))
    corpus.to_parquet(tmp_path / "corpus.parquet")
    queries.to_parquet(tmp_path / "queries.parquet")
    qrels.to_parquet(tmp_path / "qrels.parquet")
    output = tmp_path / "replayed.json"
    command = [
        sys.executable,
        "-c",
        "import runpy,sys; runpy.run_module('scripts.audit_run',run_name='__main__'); "
        "assert not {'torch','transformers','faiss'} & set(sys.modules)",
        "--run",
        str(source),
        "--data",
        str(tmp_path),
        "--require-replay",
        "--output",
    ]
    subprocess.run([*command, str(output)], check=True)
    replay = json.loads(output.read_text())["replay"]
    assert replay["diagnostics_verified"] is True
    assert replay["metrics"] == evaluation["metrics"]
    assert 0 < replay["max_query_error"]["mrr_at_10"] < 1e-6

    qrels.loc[0, "grade"] = 1
    qrels.to_parquet(tmp_path / "qrels.parquet")
    rejected = tmp_path / "rejected.json"
    result = subprocess.run([*command, str(rejected)], capture_output=True, text=True)
    assert result.returncode == 2
    assert "qrels fingerprint" in result.stderr
    assert not rejected.exists()
