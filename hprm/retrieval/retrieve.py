"""Rank hotwords against a first-pass transcript's phonemic embeddings."""

import argparse
import json
from pathlib import Path

import torch

from ..data.manifests import load_matrix, read_rows, rebase_paths, write_rows
from .model import image_tensor, load_model, similarity, similarity_image


@torch.inference_mode()
def rank_hotwords(model, query, bank, top_k, batch_size=256):
    if top_k < 1 or batch_size < 1:
        raise ValueError("top_k and batch_size must be positive")
    if not bank or not len(query):
        return []
    device = next(model.parameters()).device
    query = torch.as_tensor(query, dtype=torch.float32, device=device)
    scores = {}
    for start in range(0, len(bank), batch_size):
        batch = bank[start:start + batch_size]
        images = []
        for _, features in batch:
            features = torch.as_tensor(features, dtype=torch.float32, device=device)
            matrix = similarity(query, features).cpu().numpy()
            images.append(image_tensor(similarity_image(matrix)))
        probabilities = model(torch.stack(images).to(device)).softmax(dim=1)[:, 1].tolist()
        for (hotword, _), score in zip(batch, probabilities):
            scores[hotword] = max(scores.get(hotword, 0.0), score)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)

    model = load_model(args.checkpoint, args.device)
    _, entities = read_rows(args.bank, ("entity", "entity_matrix"))
    bank = [
        (row["entity"], load_matrix(args.bank, row["entity_matrix"]))
        for row in entities
    ]
    columns, queries = read_rows(args.queries, ("id", "pred_text_matrix"))
    result_columns = ["hotwords", "hotword_scores"]
    for row in queries:
        query = load_matrix(args.queries, row["pred_text_matrix"])
        ranking = rank_hotwords(model, query, bank, args.top_k, args.batch_size)
        row["hotwords"] = json.dumps([word for word, _ in ranking], ensure_ascii=False)
        row["hotword_scores"] = json.dumps([score for _, score in ranking])
    columns = [column for column in columns if column not in result_columns]
    rebase_paths(queries, args.queries, args.output, ("pred_text_matrix", "audio"))
    write_rows(args.output, columns + result_columns, queries)


if __name__ == "__main__":
    main()
