"""Run first-pass or hotword-conditioned ASR with a supported backend."""

import argparse
import json
from pathlib import Path
import subprocess

from ..data.manifests import read_rows, rebase_paths, write_rows


def whisper_prompt(words, language):
    if not words:
        return None
    if language == "zh":
        return f"今天演讲的主题是这个呃，{'、'.join(words)}。好，那我就继续讲。"
    return f"The topic of today’s speech is, ah, {', '.join(words)}. Okay, then I’ll continue."


def qwen_prompt(words, language):
    if language == "zh":
        focus = f"请重点关注这些热词：{json.dumps(words, ensure_ascii=False)}。" if words else ""
        return "请识别这段音频并输出完整转写。" + focus + '请用 JSON 输出，字段名为“音频内容”。'
    focus = f" Pay special attention to these hotwords: {json.dumps(words)}." if words else ""
    return 'Transcribe the entire audio.' + focus + ' Return JSON with a "transcript" field.'


def decode_qwen_response(text):
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            fields = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return text.strip()
        for key in ("音频内容", "transcript"):
            if isinstance(fields.get(key), str):
                return fields[key].strip()
    return text.strip()


def recognizer(args):
    if args.backend == "seaco":
        from funasr import AutoModel

        model = AutoModel(
            model=args.model or "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            model_revision=args.revision or "v2.0.4",
            device=args.device,
            disable_update=True,
        )

        def transcribe(audio, words):
            options = {"hotword": " ".join(words)} if words else {}
            return model.generate(input=str(audio), batch_size_s=1, **options)[0]["text"]

        return transcribe

    if args.backend == "whisper":
        import whisper

        model = whisper.load_model(args.model or "small", device=args.device)

        def transcribe(audio, words):
            return model.transcribe(
                str(audio), language=args.language, initial_prompt=whisper_prompt(words, args.language),
                fp16=model.device.type == "cuda",
            )["text"]

        return transcribe

    import numpy as np
    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    model_id = args.model or "Qwen/Qwen2-Audio-7B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id, revision=args.revision)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_id, revision=args.revision, torch_dtype="auto"
    ).to(args.device).eval()

    @torch.inference_mode()
    def transcribe(audio, words):
        sample_rate = processor.feature_extractor.sampling_rate
        raw_audio = subprocess.check_output(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-f", "f32le",
             "-ac", "1", "-ar", str(sample_rate), "pipe:1"]
        )
        waveform = np.frombuffer(raw_audio, dtype="<f4").copy()
        conversation = [{
            "role": "user",
            "content": [{"type": "audio"}, {"type": "text", "text": qwen_prompt(words, args.language)}],
        }]
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = processor(
            text=prompt, audios=[waveform], sampling_rate=sample_rate, return_tensors="pt"
        ).to(model.device)
        generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        response = processor.batch_decode(
            generated[:, inputs.input_ids.size(1):], skip_special_tokens=True
        )[0]
        return decode_qwen_response(response)

    return transcribe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("seaco", "whisper", "qwen2-audio"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=3, help="Use 0 for unprompted ASR")
    parser.add_argument("--transcript-column", default="hypothesis")
    args = parser.parse_args(argv)
    if args.top_k < 0:
        parser.error("--top-k must be nonnegative")
    required = ["id", "audio"]
    if args.top_k:
        required.append("hotwords")
    columns, rows = read_rows(args.input, required)
    transcribe = recognizer(args)
    for row in rows:
        words = json.loads(row["hotwords"])[:args.top_k] if args.top_k else []
        row[args.transcript_column] = transcribe(args.input.parent / row["audio"], words).strip()
    rebase_paths(rows, args.input, args.output, ("audio", "pred_text_matrix"))
    columns = [name for name in columns if name != args.transcript_column]
    write_rows(args.output, columns + [args.transcript_column], rows)


if __name__ == "__main__":
    main()
