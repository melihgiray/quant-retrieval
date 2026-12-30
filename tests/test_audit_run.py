import hashlib
import json
import subprocess
import sys

import pytest
from scripts import audit_run

from tests.test_replay import saved_fixture
from tests.test_result_audit import diagnostic_record


def test_audit_command_preserves_source_and_never_loads_a_model(tmp_path):
    source, output = tmp_path / "run.json", tmp_path / "audit.json"
    source.write_text(json.dumps(diagnostic_record()))
    original = source.read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy,sys; runpy.run_module('scripts.audit_run', run_name='__main__'); "
            "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules",
            "--run",
            str(source),
            "--output",
            str(output),
        ],
        check=True,
    )
    report = json.loads(output.read_text())
    assert report["source"]["sha256"] == hashlib.sha256(original).hexdigest()
    assert report["rankings"]["recorded"] is True
    assert report["relevance_recomputed"] is False
    assert source.read_bytes() == original


def test_audit_command_protects_existing_output_before_reading_input(tmp_path, monkeypatch):
    output = tmp_path / "keep.json"
    output.write_text("keep")
    monkeypatch.setattr(
        sys, "argv", ["audit", "--run", str(tmp_path / "missing"), "--output", str(output)]
    )
    with pytest.raises(SystemExit):
        audit_run.main()
    assert output.read_text() == "keep"


def audit_args(tmp_path, monkeypatch, record):
    source, output = tmp_path / "run.json", tmp_path / "audit.json"
    source.write_text(json.dumps(record))
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--run", str(source), "--data", str(tmp_path), "--output", str(output)],
    )
    return output


def test_data_audit_binds_each_original_file_to_the_report(tmp_path, monkeypatch):
    record, tables = saved_fixture()
    output = audit_args(tmp_path, monkeypatch, record)
    expected = {}
    for name, frame in zip(("corpus", "queries", "qrels"), tables, strict=True):
        path = tmp_path / f"{name}.parquet"
        frame.to_parquet(path)
        expected[name] = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    audit_run.main()
    report = json.loads(output.read_text())
    assert report["table_sources"] == expected
    assert report["relevance_recomputed"] is True
    assert "delta hedge" not in output.read_text()


@pytest.mark.parametrize("change,message", [("test", "train or val"), ("legacy", "fingerprints")])
def test_data_audit_checks_protocol_before_opening_tables(
    tmp_path, monkeypatch, capsys, change, message
):
    record, _ = saved_fixture()
    if change == "test":
        record["split"] = "test"
    else:
        record.pop("dataset_sha256")
    output = audit_args(tmp_path, monkeypatch, record)
    with pytest.raises(SystemExit):
        audit_run.main()
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_data_audit_protects_even_a_missing_input_path(tmp_path, monkeypatch, capsys):
    audit_args(tmp_path, monkeypatch, diagnostic_record())
    sys.argv[-1] = str(tmp_path / "corpus.parquet")
    with pytest.raises(SystemExit):
        audit_run.main()
    assert "dataset input" in capsys.readouterr().err


def test_required_replay_refuses_to_fall_back_to_a_weaker_check(tmp_path, monkeypatch, capsys):
    record, _ = saved_fixture(rankings=False)
    output = audit_args(tmp_path, monkeypatch, record)
    sys.argv.append("--require-replay")
    with pytest.raises(SystemExit):
        audit_run.main()
    assert "--save-rankings" in capsys.readouterr().err
    del sys.argv[3:5]
    with pytest.raises(SystemExit):
        audit_run.main()
    assert "requires --data" in capsys.readouterr().err
    assert not output.exists()


def test_missing_rankings_still_allow_explicit_dataset_checks(tmp_path, monkeypatch, capsys):
    record, tables = saved_fixture(rankings=False)
    output = audit_args(tmp_path, monkeypatch, record)
    for name, frame in zip(("corpus", "queries", "qrels"), tables, strict=True):
        frame.to_parquet(tmp_path / f"{name}.parquet")
    audit_run.main()
    assert "verified_evaluation_inputs" in capsys.readouterr().out
    assert json.loads(output.read_text())["relevance_recomputed"] is False
