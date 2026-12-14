# H-PRM

**A Pluggable Hotword Pre-Retrieval Module for Various Speech Recognition Systems**

CIKM 2025 · [Paper](https://arxiv.org/abs/2508.18295) · [Dataset](https://huggingface.co/datasets/fizz2026/hprm-eval) · [Citation](#citation)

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

## Repository layout

| Path | Contents |
| --- | --- |
| `hprm/data/` | SAM-BERT feature extraction and manifest I/O |
| `hprm/retrieval/` | Cosine similarity, CNN scoring, and candidate ranking |
| `hprm/training/` | Training pairs, hard-negative mining, and classifier training |
| `hprm/evaluation/` | ASR backends and benchmark metrics |
| `docs/` | Usage instructions and evaluation data provenance |
| `examples/` | Example transcript and hotword inputs |

## Evaluation datasets

The release contains 6,984 evaluation utterances from filtered AISHELL-1 development and test subsets and from Mandarin and English subsets of Common Voice 19.0. It includes audio, evaluation references, first-pass transcripts, and hotword annotations. [Hugging Face dataset card](https://huggingface.co/datasets/fizz2026/hprm-eval) · [Data guide and export instructions](docs/datasets.md)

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
