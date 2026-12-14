"""Build CNN training pairs and mine negatives from a previous ranking."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from ..data.manifests import load_matrix, read_rows, write_rows
from ..evaluation.metrics import edit_distance, mentions, tokens
from ..retrieval.model import similarity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-mer", type=float, default=0.02)
    parser.add_argument("--max-mer", type=float, default=0.20)
    parser.add_argument("--hard-negatives", action="store_true")
    parser.add_argument(
        "--augmented", type=Path,
        help="Optional TSV of matching reference_matrix and augmented entity_matrix paths",
    )
    args = parser.parse_args(argv)
    required = ["id", "pred_text_matrix", "reference", "pred_text", "true_hotwords"]
    if args.hard_negatives:
        required.append("hotwords")
    _, queries = read_rows(args.queries, required)
    _, entities = read_rows(args.bank, ("entity", "entity_matrix"))
    bank = {row["entity"]: row["entity_matrix"] for row in entities}
    rng = random.Random(args.seed)
    rows = []
    feature_dir = Path(args.output.stem + "_pairs")
    (args.output.parent / feature_dir).mkdir(parents=True, exist_ok=True)

    def save(asr, hotword, label):
        relative_path = feature_dir / f"{len(rows):08d}.npy"
        matrix = similarity(torch.as_tensor(asr), torch.as_tensor(hotword))
        np.save(args.output.parent / relative_path, matrix.numpy().T, allow_pickle=False)
        rows.append({"data": relative_path.as_posix(), "label": label})

    for row in queries:
        truth = json.loads(row["true_hotwords"])
        reference = tokens(row["reference"])
        if not truth or not reference:
            continue
        mer = edit_distance(reference, tokens(row["pred_text"])) / len(reference)
        if not args.min_mer <= mer <= args.max_mer:
            continue
        asr = load_matrix(args.queries, row["pred_text_matrix"])
        if not len(asr):
            continue
        for word in truth:
            save(asr, load_matrix(args.bank, bank[word]), 1)

        known = {tuple(tokens(word)) for word in truth}
        choices = json.loads(row["hotwords"]) if args.hard_negatives else list(bank)
        candidates = [
            word for word in choices
            if tuple(tokens(word)) not in known and not mentions(reference, word)
        ]
        if candidates:
            word = candidates[0] if args.hard_negatives else rng.choice(candidates)
            save(asr, load_matrix(args.bank, bank[word]), 0)

    if args.augmented:
        _, augmented = read_rows(args.augmented, ("reference_matrix", "entity_matrix"))
        for row in augmented:
            save(
                load_matrix(args.augmented, row["reference_matrix"]),
                load_matrix(args.augmented, row["entity_matrix"]),
                1,
            )
    if not rows:
        parser.error("No training pairs matched the supplied inputs and MER range")
    write_rows(args.output, ["data", "label"], rows)


if __name__ == "__main__":
    main()
