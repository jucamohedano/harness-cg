"""Join a private trace archive and new verified runs with per-attempt review metadata."""

import argparse
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from prepare_openenv import IDENTITY, digest, verified


def attempts(archive, runs):
    columns = [*IDENTITY, "family", "mode", "trace_json"]
    for batch in pq.ParquetFile(archive).iter_batches(columns=columns):
        yield from batch.to_pylist()
    for tag, directory in runs:
        for path in sorted(Path(directory).glob("rlm-*.json")):
            raw = path.read_bytes().decode("utf-8")
            trace = json.loads(raw)
            yield dict(
                id=f"{tag}:{int(path.stem[4:])}",
                family=trace["family"],
                mode=trace["mode"],
                trace_json=raw,
                sha256=digest(raw),
                question_sha256=digest(trace["question"]),
                context_sha256=digest(trace["context"]),
            )


def inventory(rows, annotations):
    seen = set()
    for index, row in enumerate(rows):
        trace = verified(row, index, seen)
        row = dict(row, exact=trace["exact"], complete=trace["complete"])
        key = row["id"]
        labels = annotations[key]
        if labels["sha256"] != row["sha256"] or labels.get("id", key) != key:
            raise ValueError(f"annotation mismatch at {index}")
        if any(labels[k] != row[k] for k in row.keys() & labels.keys()):
            raise ValueError(f"conflicting fields at {index}")
        yield {**row, **labels}
    if seen != set(annotations):
        raise ValueError("missing traces for annotated IDs")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", nargs=2, action="append", metavar=("TAG", "VERIFIED_DIR"), default=[])
    args = p.parse_args()
    labels = json.loads(args.annotations.read_bytes())
    table = pa.Table.from_pylist(list(inventory(attempts(args.archive, args.run), labels)))
    with args.output.open("xb") as f:
        pq.write_table(table, f, compression="zstd", row_group_size=32)
    print(f"rows={table.num_rows}")
