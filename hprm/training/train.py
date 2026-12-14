"""Train the original five-layer H-PRM classifier with AdamW."""

import argparse
from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import RandomResizedCrop

from ..data.manifests import load_matrix, read_rows
from ..retrieval.model import SimpleCNN, image_tensor, load_model, similarity_image


class SimilarityDataset(Dataset):
    def __init__(self, manifest, augment=False):
        self.manifest = manifest
        _, self.rows = read_rows(manifest, ("data", "label"))
        if not self.rows:
            raise ValueError(f"{manifest} has no training pairs")
        if any(row["label"] not in ("0", "1") for row in self.rows):
            raise ValueError(f"{manifest} labels must be 0 or 1")
        self.crop = RandomResizedCrop((120, 60), scale=(0.8, 1.0)) if augment else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # Original experiment files store hotword tokens along rows.
        matrix = load_matrix(self.manifest, row["data"]).T
        image = similarity_image(matrix, stretch=self.crop is not None and random.random() < 0.5)
        if self.crop is not None:
            image = self.crop(image)
        return image_tensor(image), int(row["label"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = (
        load_model(args.initialize_from, args.device)
        if args.initialize_from else SimpleCNN().to(args.device)
    )
    train = DataLoader(SimilarityDataset(args.train, augment=True), args.batch_size, shuffle=True)
    validation = DataLoader(SimilarityDataset(args.validation), args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.7, patience=3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels in train:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images.to(args.device)), labels.to(args.device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            correct = sum(
                (model(images.to(args.device)).argmax(1).cpu() == labels).sum().item()
                for images, labels in validation
            )
        accuracy = correct / len(validation.dataset)
        scheduler.step(accuracy)
        print(f"Epoch {epoch}: validation accuracy {accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({"state_dict": model.state_dict()}, args.output)


if __name__ == "__main__":
    main()
