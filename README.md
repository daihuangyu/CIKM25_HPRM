# H-PRM

**A Pluggable Hotword Pre-Retrieval Module for Various Speech Recognition Systems**

**Official implementation** of the CIKM 2025 paper. [Paper](https://arxiv.org/abs/2508.18295) · [Dataset](https://huggingface.co/datasets/fizz2026/hprm-eval) · [Citation](#citation)

H-PRM filters a large hotword list before contextual speech recognition. It compares SAM-BERT phonemic embeddings of first-pass transcripts and candidate hotwords, then scores each cosine similarity matrix with a five-layer CNN. The top candidates can bias SeACo-Paraformer or prompt Whisper and Qwen2-Audio-Instruct.

![H-PRM system overview showing phonemic embedding, hotword pre-retrieval, and contextual ASR](docs/assets/figure-1.webp)

*H-PRM system overview from [Figure 1 of the paper](https://arxiv.org/html/2508.18295v1#S1.F1).*

## Quick start

Install the core dependencies under Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python -m hprm --help
```

With precomputed phonemic features and a trained checkpoint, run retrieval with the query and bank manifests.

```sh
python -m hprm retrieve \
  --queries outputs/queries.tsv --bank outputs/bank.tsv \
  --checkpoint checkpoints/hprm.pt --top-k 50 --output outputs/ranked.tsv
```

The [usage guide](docs/usage.md) shows how to generate SAM-BERT features, train the classifier, and run contextual ASR. The [examples](examples/) provide small input files for trying the transcript and hotword formats.

## Evaluation datasets

<a href="https://huggingface.co/datasets/fizz2026/hprm-eval">
  <img src="docs/assets/hugging-face-dataset.webp" width="520" alt="Open the H-PRM evaluation dataset on Hugging Face">
</a>

The release contains **6,984 utterances** with original audio, source and evaluation transcripts, first-pass ASR output, and per-utterance hotword labels. Select a subset to browse its recordings and annotations in the Hugging Face viewer.

| Evaluation subset | Utterances |
| --- | ---: |
| [AISHELL-1 dev](https://huggingface.co/datasets/fizz2026/hprm-eval/viewer/aishell_dev/test) | 1,319 |
| [AISHELL-1 test](https://huggingface.co/datasets/fizz2026/hprm-eval/viewer/aishell_test/test) | 781 |
| [Common Voice 19.0 Mandarin](https://huggingface.co/datasets/fizz2026/hprm-eval/viewer/common_voice_zh/test) | 4,090 |
| [Common Voice 19.0 English](https://huggingface.co/datasets/fizz2026/hprm-eval/viewer/common_voice_en/test) | 794 |

[Dataset card](https://huggingface.co/datasets/fizz2026/hprm-eval) · [Provenance and export instructions](docs/datasets.md)

## Repository layout

| Path | Contents |
| --- | --- |
| `hprm/data/` | SAM-BERT feature extraction and manifest I/O |
| `hprm/retrieval/` | Cosine similarity, CNN scoring, and candidate ranking |
| `hprm/training/` | Training pairs, hard-negative mining, and classifier training |
| `hprm/evaluation/` | ASR backends and benchmark metrics |
| `docs/` | Usage instructions and evaluation data provenance |
| `examples/` | Example transcript and hotword inputs |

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
