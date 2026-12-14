# Evaluation datasets

The H-PRM release contains four speech evaluation subsets with the archived reference transcripts, per-utterance hotword annotations, candidate lists, and first-pass transcripts. Each configuration exposes a `test` split. `aishell_dev` refers to the upstream AISHELL-1 development split. [Hugging Face dataset](https://huggingface.co/datasets/fizz2026/hprm-eval) · [Paper](https://arxiv.org/abs/2508.18295)

| Configuration | Source | Utterances | Archived candidate hotwords |
| --- | --- | ---: | ---: |
| `aishell_dev` | AISHELL-1 development | 1,319 | 591 |
| `aishell_test` | AISHELL-1 test | 781 | 393 |
| `common_voice_zh` | Common Voice 19.0 Mandarin (`zh-CN`) | 4,090 | 3,800 |
| `common_voice_en` | Common Voice 19.0 English (`en`) | 794 | 565 |

## How the subsets were prepared

- **AISHELL-1.** The paper's evaluation subsets were filtered from earlier contextual-ASR subsets of 1,334 development and 808 test utterances. The archived evaluation references remove 15 development and 27 test utterances. The candidate list recovered for AISHELL test contains 393 distinct entries. Table 3 reports 394.
- **Common Voice.** The paper describes filtering first-pass Paraformer transcripts at a 10% mixed-error-rate threshold and using Qwen2.5-32B-Instruct to identify candidate terms. The evaluation selection was recovered from the archived manifests, with all audio matched to the corresponding public Common Voice 19.0 clip.

The dataset card documents the retained fields, reference normalization, source terms, and exclusions. [AISHELL-1 at OpenSLR](https://www.openslr.org/33/) · [Mozilla Common Voice datasets](https://common-voice.github.io/common-voice-docs/en/datasets/)

## Export an evaluation split

Install the optional Hugging Face libraries and export a split to a local directory. The script writes `utterances.tsv`, `hotwords.txt`, and an `audio/` folder.

```sh
python -m pip install datasets huggingface_hub
python scripts/export_eval.py aishell_dev --output data/aishell_dev
```

Use the exported TSV as the query input and its vocabulary as the bank input in the [usage guide](usage.md#2-extract-phonemic-embeddings). The TSV already includes first-pass transcripts and evaluation references. When scoring new first-pass ASR predictions, generate a new `pred_text` column from the exported audio.
