"""Build the query and hotword feature manifests using SAM-BERT."""

import argparse
from pathlib import Path
import string

import numpy as np
import torch

from .manifests import read_rows, rebase_paths, write_rows


def normalize(text, language):
    if language == "zh":
        punctuation = string.punctuation + "，。！？、：；“”‘’（）【】《》…"
        return "".join(text.lower().translate(str.maketrans("", "", punctuation)).split())
    text = text.lower().translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return " ".join(text.split())


class SambertEncoder:
    def __init__(self, language, resources, config, checkpoint, device):
        import ttsfrd
        import yaml
        from kantts.models import model_builder
        from kantts.utils.ling_unit.ling_unit import KanTtsLinguisticUnit

        self.language = language
        self.device = torch.device(device)
        self.frontend = ttsfrd.TtsFrontendEngine()
        if not self.frontend.initialize(str(resources)):
            raise RuntimeError(f"Could not initialize the SAM-BERT frontend using {resources}")
        self.frontend.set_lang_type({"zh": "PinYin", "en": "EnGB"}[language])

        with config.open(encoding="utf-8") as source:
            config_data = yaml.safe_load(source)
        self.ling_unit = KanTtsLinguisticUnit(config_data)
        unit_sizes = self.ling_unit.get_unit_size().copy()
        if language == "en":
            for unit in ("sy", "tone", "syllable_flag", "word_segment", "emotion", "speaker"):
                if unit in unit_sizes:
                    unit_sizes[unit] -= 1
        config_data["Model"]["KanTtsSAMBERT"]["params"].update(unit_sizes)
        models, _, _ = model_builder(config_data, self.device)
        model = models["KanTtsSAMBERT"]
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        missing, _ = model.load_state_dict(weights["model"], strict=False)
        if {"text_encoder.sy_emb.weight", "text_encoder.tone_emb.weight"} & set(missing):
            raise ValueError("SAM-BERT checkpoint is missing the syllable or tone embeddings")
        self.encoder = model.to(self.device).eval().text_encoder

    @torch.inference_mode()
    def encode(self, text):
        text = normalize(text, self.language)
        if not text:
            return np.empty((0, self.encoder.sy_emb.embedding_dim), dtype=np.float32)
        lines = self.frontend.gen_tacotron_symbols(text).splitlines()
        symbols = " ".join(line.split("\t", 1)[1] for line in lines if "\t" in line)
        if not symbols:
            raise ValueError(f"SAM-BERT returned no phonemic tokens for {text!r}")
        syllables, tones, *_ = self.ling_unit.encode_symbol_sequence(symbols)
        # KanTTS appends an end token. The original retrieval excludes break markers.
        indices = [index for index, token in enumerate(symbols.split()) if not token.startswith("{#")]
        syllables = torch.as_tensor(syllables[:-1], dtype=torch.long, device=self.device)[indices]
        tones = torch.as_tensor(tones[:-1], dtype=torch.long, device=self.device)[indices]
        return (self.encoder.sy_emb(syllables) + self.encoder.tone_emb(tones)).cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("queries", "bank"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=("zh", "en"), required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    encoder = SambertEncoder(
        args.language, args.resources, args.config, args.checkpoint, args.device
    )

    if args.kind == "bank":
        words = args.input.read_text(encoding="utf-8").splitlines()
        columns, rows = ["entity"], [{"entity": word.strip()} for word in words if word.strip()]
        text_column, matrix_column = "entity", "entity_matrix"
    else:
        columns, rows = read_rows(args.input, ("id", "pred_text"))
        text_column, matrix_column = "pred_text", "pred_text_matrix"
        rebase_paths(rows, args.input, args.output, ("audio",))

    feature_dir = args.output.stem + "_features"
    (args.output.parent / feature_dir).mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        features = encoder.encode(row[text_column])
        if args.kind == "bank" and not len(features):
            raise ValueError(f"Hotword {row[text_column]!r} has no phonemic tokens")
        relative_path = Path(feature_dir) / f"{index:08d}.npy"
        np.save(args.output.parent / relative_path, features, allow_pickle=False)
        row[matrix_column] = relative_path.as_posix()
    write_rows(args.output, [name for name in columns if name != matrix_column] + [matrix_column], rows)


if __name__ == "__main__":
    main()
