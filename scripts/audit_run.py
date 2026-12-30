"""Audit a saved train/validation evaluation, optionally with its original tables."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

from quant_retrieval.eval.audit import audit_result
from quant_retrieval.eval.results import parse_record, write_result


def _audit_tables(record: dict, paths: dict[str, Path]) -> dict:
    import pandas as pd

    from quant_retrieval.eval.replay import verify_dataset

    tables, sources = {}, {}
    for name, path in paths.items():
        contents = path.read_bytes()
        tables[name] = pd.read_parquet(BytesIO(contents))
        sources[name] = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(contents).hexdigest(),
        }
    report = verify_dataset(record, **tables)
    report["table_sources"] = sources
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="verify the original processed parquet tables")
    parser.add_argument(
        "--require-replay",
        action="store_true",
        help="fail unless all saved rankings can be scored against verified labels",
    )
    args = parser.parse_args()
    if args.require_replay and args.data is None:
        parser.error("--require-replay requires --data")
    tables = {}
    if args.data is not None:
        tables = {name: args.data / f"{name}.parquet" for name in ("corpus", "queries", "qrels")}
        if args.output.resolve() in {path.resolve() for path in tables.values()}:
            parser.error("audit output must not replace a dataset input")
    if args.output.resolve() == args.run.resolve():
        parser.error("audit output must differ from its source")
    if args.output.exists() or args.output.is_symlink():
        parser.error("audit output exists; choose a new path")
    try:
        contents = args.run.read_bytes()
        record = parse_record(contents, args.run)
        report = audit_result(record)
        if tables:
            if not report["provenance"]["dataset_identity_recorded"]:
                parser.error("--data requires recorded dataset fingerprints")
            if args.require_replay and not report["rankings"]["recorded"]:
                parser.error("--require-replay needs rankings saved with --save-rankings")
            report = _audit_tables(record, tables)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report["source"] = {
        "path": str(args.run.resolve()),
        "sha256": hashlib.sha256(contents).hexdigest(),
    }
    write_result(report, args.output, overwrite=False)
    print(
        f"{report['scope']}: {report['protocol']['counts']['queries']} queries; wrote {args.output}"
    )


if __name__ == "__main__":
    main()
