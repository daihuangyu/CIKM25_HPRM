# H-PRM

**A Pluggable Hotword Pre-Retrieval Module for Various Speech Recognition Systems**

CIKM 2025 · [Paper](https://arxiv.org/abs/2508.18295) · [ACM proceedings](https://doi.org/10.1145/3746252.3760880) · [Citation](#citation)

H-PRM filters a large hotword list before contextual speech recognition. It compares SAM-BERT phonemic embeddings of first-pass transcripts and candidate hotwords, then scores each cosine similarity matrix with a five-layer CNN. The top candidates can bias SeACo-Paraformer or prompt Whisper and Qwen2-Audio-Instruct.

```mermaid
flowchart LR
    A[First-pass ASR text] --> B[Transcript embeddings]
    C[Hotword list] --> D[Hotword embeddings]
    B --> E[Cosine similarity matrices]
    D --> E
    E --> F[CNN scores]
    F --> G[Top-N hotwords]
    G --> H[Contextual ASR]
```

## Installation

Use Python 3.10 or later and install a matching PyTorch and torchvision build for your device.

```sh
python -m pip install -r requirements.txt
```

Feature extraction also requires `PyYAML`, `kantts`, and `ttsfrd`. The SAM-BERT encoder was tested with `kantts==1.0.1` and `ttsfrd==0.2.1`. Install them in the environment used for `hprm.embed`. [KAN-TTS setup](https://github.com/modelscope/KAN-TTS)

## Quick start

Run the commands from the repository root. The examples use your own input data and checkpoints.

### 1. Prepare transcripts and hotwords

Put one hotword per line in `data/hotwords.txt`. Save the first-pass transcripts as a UTF-8 TSV with an `id` and `pred_text` column. Include `audio` for downstream decoding and add `reference` and `true_hotwords` for training or evaluation. Give each utterance a unique ID, use a JSON array for `true_hotwords`, and write file references relative to the TSV that contains them.

```tsv
id	pred_text	audio	reference	true_hotwords
example-1	明天我要坐火车去北经看朋友	audio/example-1.wav	明天我要坐火车去北京看朋友	["北京"]
```

To create `pred_text` from an audio manifest, run `hprm.asr` with `--top-k 0 --transcript-column pred_text`. For a first-pass Paraformer baseline, use the `seaco` backend with the desired `--model` and `--revision`.

### 2. Extract phonemic embeddings

Use the same SAM-BERT model for the transcripts and hotword bank. The Mandarin example uses the `zhibei_emo` configuration and `zhitian_emo` weights. For English use `--language en` and the `luna` configuration and weights. [Mandarin SAM-BERT](https://modelscope.cn/models/speech_tts/speech_sambert-hifigan_tts_zh-cn_multisp_pretrain_16k) · [English SAM-BERT](https://modelscope.cn/models/iic/speech_sambert-hifigan_tts_luna_en-gb_16k)

```sh
sambert=models/sambert-zh
embed() {
  python -m hprm.embed "$@" --language zh \
    --resources "$sambert/resource" \
    --config "$sambert/voices/zhibei_emo/am/config.yaml" \
    --checkpoint "$sambert/voices/zhitian_emo/am/ckpt/checkpoint_0.pth"
}

embed queries --input data/first_pass.tsv --output outputs/queries.tsv
embed bank --input data/hotwords.txt --output outputs/bank.tsv
```

If you already have token-by-feature `.npy` embeddings, pass their manifests directly to retrieval. The query manifest needs `id` and `pred_text_matrix`. The hotword bank needs `entity` and `entity_matrix`.

### 3. Retrieve the top hotwords

Provide a compatible H-PRM checkpoint or [train one](#training). Retrieval accepts the original Lightning checkpoints and checkpoints written by `hprm.train`.

```sh
python -m hprm.retrieve \
  --queries outputs/queries.tsv --bank outputs/bank.tsv \
  --checkpoint checkpoints/hprm.pt --top-k 50 --output outputs/ranked.tsv
```

The output adds ranked `hotwords` and `hotword_scores` as JSON arrays while preserving metadata from the query manifest.

### 4. Decode and evaluate

| Backend | CLI value | Additional dependencies |
| --- | --- | --- |
| SeACo-Paraformer | `seaco` | `funasr`, `modelscope` |
| Whisper | `whisper` | `openai-whisper`, FFmpeg |
| Qwen2-Audio-Instruct | `qwen2-audio` | `transformers==4.52.2`, FFmpeg |

Use the ranked manifest with its `audio` column. Set the number of terms passed to ASR with `--top-k`. Add `--device cuda:0` to run decoding on a CUDA device.

```sh
python -m hprm.asr --backend whisper --language zh --top-k 3 \
  --input outputs/ranked.tsv --output outputs/whisper.tsv
python -m hprm.metrics --input outputs/whisper.tsv \
  --hotwords data/hotwords.txt --top-k 3
```

With annotated references, the scorer reports sentence-level hotword pre-recall (PrRR), word-level hotword post-recall (PRR), and mixed error rate (MER) when the relevant columns are present. Supplying the vocabulary enables post-precision and post-F1.

## Training

Embed the annotated training and validation splits separately with the [query command](#2-extract-phonemic-embeddings). Include all annotated hotwords in the feature bank. `hprm.prepare` builds labeled similarity matrices from transcripts in the chosen MER range, which defaults to 2–20%.

```sh
python -m hprm.prepare --queries outputs/train_queries.tsv --bank outputs/bank.tsv \
  --output outputs/train_pairs.tsv
python -m hprm.prepare --queries outputs/val_queries.tsv --bank outputs/bank.tsv \
  --output outputs/val_pairs.tsv
python -m hprm.train --train outputs/train_pairs.tsv --validation outputs/val_pairs.tsv \
  --output checkpoints/hprm.pt
```

For the next round, run retrieval on the training split with the previous checkpoint and pass the ranking to `hprm.prepare --hard-negatives`. This selects the first ranked candidate absent from the annotated hotwords and reference transcript. To add augmented positives, supply a TSV with `reference_matrix` and `entity_matrix` via `--augmented`. Use `hprm.train --initialize-from` to start from the previous checkpoint.

The trainer also accepts the original `data` and `label` TSV format. Each `data` file contains a normalized similarity matrix with hotword tokens along rows and transcript tokens along columns.

## Reproducing the paper

The paper evaluates on AISHELL dev/test and Common Voice zh/en. Reproducing the reported scores requires the corresponding dataset splits, checkpoints, and ASR settings. This repository contains the experiment code. [Experimental setup and results](https://arxiv.org/pdf/2508.18295)

## Citation

If you use H-PRM in your research, please cite the CIKM 2025 paper.

```bibtex
@inproceedings{dai2025hprm,
  author    = {Dai, Huangyu and Mao, Lingtao and Chen, Ben and Wang, Zihan and
               Liang, Zihan and Han, Ying and Lei, Chenyi and Li, Han},
  title     = {{H-PRM}: A Pluggable Hotword Pre-Retrieval Module for Various Speech Recognition Systems},
  booktitle = {Proceedings of the 34th ACM International Conference on Information and Knowledge Management},
  year      = {2025},
  pages     = {4695--4699},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3746252.3760880},
  url       = {https://doi.org/10.1145/3746252.3760880}
}
```
