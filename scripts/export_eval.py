"""Export a Hugging Face H-PRM split as audio and a local TSV manifest."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile


REPO = "fizz2026/hprm-eval"
CONFIGS = ("aishell_dev", "aishell_test", "common_voice_zh", "common_voice_en")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", choices=CONFIGS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    from datasets import Audio, load_dataset
    from huggingface_hub import hf_hub_download

    rows = load_dataset(REPO, args.config, split="test", revision=args.revision, streaming=True)
    rows = rows.cast_column("audio", Audio(decode=False))
    audio_dir = args.output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    bank = hf_hub_download(
        REPO, f"hotwords/{args.config}.txt", repo_type="dataset", revision=args.revision
    )

    manifest = args.output / "utterances.tsv"
    pending = manifest.with_suffix(".tmp")
    columns = ("id", "audio", "pred_text", "reference", "true_hotwords")
    with pending.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, delimiter="\t")
        writer.writerow(columns)
        for row in rows:
            filename = Path(row["audio"]["path"]).name
            stem = Path(filename).stem
            if stem != row["id"] or Path(filename).suffix not in (".wav", ".mp3"):
                raise ValueError(f"Unexpected audio filename for {row['id']}")
            (audio_dir / filename).write_bytes(row["audio"]["bytes"])
            writer.writerow([
                row["id"], f"audio/{filename}", row["pred_text"], row["reference"],
                json.dumps(row["true_hotwords"], ensure_ascii=False),
            ])
    copyfile(bank, args.output / "hotwords.txt")
    pending.replace(manifest)


if __name__ == "__main__":
    main()
