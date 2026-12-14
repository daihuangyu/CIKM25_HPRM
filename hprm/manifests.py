"""TSV and relative-path inputs shared by the experiment commands."""

import csv
import os
from pathlib import Path

import numpy as np


def read_rows(path, required=()):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        return reader.fieldnames, list(reader)


def write_rows(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_matrix(manifest, filename):
    return np.load(manifest.parent / Path(filename), allow_pickle=False)


def rebase_paths(rows, source, target, columns):
    for row in rows:
        for column in columns:
            if row.get(column):
                row[column] = os.path.relpath(source.parent / row[column], target.parent)
