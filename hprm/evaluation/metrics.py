"""Evaluate hotword pre-recall and downstream ASR output."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

from ..data.manifests import read_rows


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[\u3400-\u9fff]|[^\W\u3400-\u9fff]+", text)


def mentions(text, phrase):
    phrase = tokens(phrase)
    return bool(phrase) and any(
        text[start:start + len(phrase)] == phrase
        for start in range(len(text) - len(phrase) + 1)
    )


def edit_distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        next_row = [index]
        for pos, actual in enumerate(hypothesis, 1):
            next_row.append(min(row[pos] + 1, next_row[-1] + 1, row[pos - 1] + (expected != actual)))
        row = next_row
    return row[-1]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--hotwords", type=Path, help="Candidate vocabulary for post-precision")
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args(argv)
    if args.top_k < 0:
        parser.error("--top-k must be nonnegative")

    columns, rows = read_rows(args.input, ("reference", "true_hotwords"))
    vocab = None
    if args.hotwords:
        words = args.hotwords.read_text(encoding="utf-8").splitlines()
        vocab = {tuple(tokens(word)): word for word in words if tokens(word)}
    recalls = eligible = reference_length = edits = matched = truth_count = predicted_count = 0
    for row in rows:
        truth = {tuple(tokens(word)): word for word in json.loads(row["true_hotwords"]) if tokens(word)}
        if "hotwords" in columns and truth:
            recalled = {tuple(tokens(word)) for word in json.loads(row["hotwords"])[:args.top_k]}
            recalls += bool(truth.keys() & recalled)
            eligible += 1
        if "hypothesis" in columns:
            hypothesis = tokens(row["hypothesis"])
            reference = tokens(row["reference"])
            edits += edit_distance(reference, hypothesis)
            reference_length += len(reference)
            truth_count += len(truth)
            matched += sum(mentions(hypothesis, word) for word in truth.values())
            if vocab is not None:
                candidates = vocab | truth
                predicted_count += sum(mentions(hypothesis, word) for word in candidates.values())
    result = {}
    if "hotwords" in columns:
        result["PrRR"] = ratio(recalls, eligible)
    if "hypothesis" in columns:
        result["MER"] = ratio(edits, reference_length)
        result["PRR"] = ratio(matched, truth_count)
        if vocab is not None:
            result["PPR"] = ratio(matched, predicted_count)
            result["PF1"] = ratio(2 * matched, truth_count + predicted_count)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
