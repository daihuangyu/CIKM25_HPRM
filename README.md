# H-PRM

H-PRM is a hotword pre-retrieval module for automatic speech recognition. It ranks a vocabulary by comparing the phonemic embeddings of each hotword with those of a first-pass transcript. A five-layer CNN scores the resulting cosine similarity matrices. The highest-scoring candidates can condition SeACo-Paraformer, Whisper-small, or Qwen2-Audio-Instruct.

Huangyu Dai, Lingtao Mao, Ben Chen, Zihan Wang, Zihan Liang, Ying Han, Chenyi Lei, and Han Li. *H-PRM: A Pluggable Hotword Pre-Retrieval Module for Various Speech Recognition Systems*. CIKM 2025. [Paper](https://arxiv.org/abs/2508.18295) · [ACM DOI](https://doi.org/10.1145/3746252.3760880)

## Install

Use Python 3.10 or later. Choose matching PyTorch and torchvision builds for your device.

```sh
python -m pip install -r requirements.txt
```

Embedding generation also needs `PyYAML`, `kantts` and `ttsfrd`. The SAM-BERT code was checked with `kantts==1.0.1` and `ttsfrd==0.2.1`. Use the frontend resources, acoustic model configuration, and acoustic checkpoint for your language. The original Chinese experiments used `zhitian_emo` weights with the `zhibei_emo` configuration. The English experiments used the `luna` voice. [KAN-TTS installation](https://github.com/modelscope/KAN-TTS) · [Mandarin SAM-BERT model](https://modelscope.cn/models/speech_tts/speech_sambert-hifigan_tts_zh-cn_multisp_pretrain_16k) · [English SAM-BERT model](https://modelscope.cn/models/iic/speech_sambert-hifigan_tts_luna_en-gb_16k)

Install the ASR dependencies for the backend you use.

| Backend | Dependencies |
| --- | --- |
| SeACo-Paraformer | `funasr`, `modelscope` |
| Whisper | `openai-whisper`, FFmpeg |
| Qwen2-Audio-Instruct | `transformers==4.52.2`, FFmpeg |

## Prepare inputs

Use UTF-8 TSVs with a header. Give each utterance a unique `id`, put one candidate per line in `hotwords.txt`, and use JSON arrays for `true_hotwords`. File references inside manifests are relative to the manifest's directory.

| Input | Columns |
| --- | --- |
| First-pass transcripts | `id`, `pred_text` |
| Audio manifest | `id`, `audio` |
| Reference metadata for training and evaluation | `reference`, `true_hotwords` on the same utterance rows |
| Existing query features | `id`, `pred_text_matrix` |
| Existing hotword features | `entity`, `entity_matrix` |

For example, `data/first_pass.tsv` can contain the following synthetic row.

```tsv
id	pred_text	audio	reference	true_hotwords
example-1	明天我要坐火车去北经看朋友	audio/example-1.wav	明天我要坐火车去北京看朋友	["北京"]
```

If you have audio and need first-pass transcripts, run the SeACo backend with `--top-k 0 --transcript-column pred_text`. Use `--model` and `--revision` to select your Paraformer baseline. The backend accepts the optional reference columns and carries them forward.

## Embed and retrieve

Use the same SAM-BERT model for transcripts and hotwords. If you already have compatible token-by-feature `.npy` arrays, provide the two feature manifests directly to `hprm.retrieve`.

```sh
sambert=models/sambert-zh
for kind in queries bank; do
  if [ "$kind" = queries ]; then
    input=data/first_pass.tsv
  else
    input=data/hotwords.txt
  fi
  python -m hprm.embed "$kind" --input "$input" --output "outputs/$kind.tsv" \
    --language zh --resources "$sambert/resource" \
    --config "$sambert/voices/zhibei_emo/am/config.yaml" \
    --checkpoint "$sambert/voices/zhitian_emo/am/ckpt/checkpoint_0.pth"
done

python -m hprm.retrieve --queries outputs/queries.tsv --bank outputs/bank.tsv \
  --checkpoint checkpoints/hprm.pt --top-k 50 --output outputs/ranked.tsv
```

`hprm.retrieve` accepts state dictionaries from both the original Lightning checkpoints and the training command below. It writes the ranked `hotwords` and their `hotword_scores` as JSON arrays.

## Train and mine hard negatives

Run pair preparation separately for the training and validation splits. Supply the annotated hotwords in the feature bank. Pair preparation selects first-pass transcripts in the specified MER range and pairs them with their annotated terms and an unrelated candidate. The preview below prepares the training split. Run the same command with the annotated validation query manifest to produce `outputs/val_pairs.tsv`.

```sh
python -m hprm.prepare --queries outputs/queries.tsv --bank outputs/bank.tsv \
  --output outputs/train_pairs.tsv
python -m hprm.train --train outputs/train_pairs.tsv --validation outputs/val_pairs.tsv \
  --output checkpoints/hprm.pt
```

For later rounds, rerun retrieval with the previous checkpoint and pass the ranked training manifest to `hprm.prepare --hard-negatives`. This picks the first ranked term that is absent from the annotated hotwords and reference transcript. An optional `--augmented` TSV accepts `reference_matrix` and `entity_matrix` paths for manually prepared augmented-positive pairs. Use `hprm.train --initialize-from` to start from a prior round's weights.

The trainer also accepts the original `data` and `label` TSV format. Each `data` file contains one normalized similarity matrix with hotword tokens along rows and transcript tokens along columns. The release includes source code and requires user-supplied data and checkpoints.

## Condition ASR and score results

Use an utterance manifest carrying both `audio` and ranked `hotwords`. Choose `--backend seaco`, `whisper`, or `qwen2-audio`. Add `--device cuda:0` for CUDA inference.

```sh
python -m hprm.asr --backend whisper --input outputs/ranked.tsv \
  --language zh --top-k 3 --output outputs/whisper.tsv
python -m hprm.metrics --input outputs/whisper.tsv --hotwords data/hotwords.txt --top-k 3
```

The scorer reports sentence-level hotword pre-recall (PrRR), word-level post-recall (PRR), and mixed error rate (MER) when the requisite columns are present. With a vocabulary file it also reports post-precision and post-F1. The paper describes the AISHELL and Common Voice evaluation subsets. Matching the reported numbers requires the corresponding splits, model checkpoints, and ASR settings. [Experimental setup](https://arxiv.org/pdf/2508.18295)
