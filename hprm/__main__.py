"""Command-line interface for the H-PRM experiment pipeline."""

import argparse
from importlib import import_module


COMMANDS = {
    "embed": ("data.embed", "Build SAM-BERT query and hotword embeddings"),
    "retrieve": ("retrieval.retrieve", "Rank the hotword candidates"),
    "prepare": ("training.prepare", "Build labeled CNN training pairs"),
    "train": ("training.train", "Train the H-PRM classifier"),
    "asr": ("evaluation.asr", "Decode audio with or without candidate hotwords"),
    "metrics": ("evaluation.metrics", "Score retrieval and contextual ASR"),
}


def main():
    parser = argparse.ArgumentParser(prog="python -m hprm", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, help=description, add_help=False)
    args, options = parser.parse_known_args()
    module, _ = COMMANDS[args.command]
    import_module(f"hprm.{module}").main(options)


if __name__ == "__main__":
    main()
