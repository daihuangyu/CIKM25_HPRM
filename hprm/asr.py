"""Compatibility entry point for hprm.evaluation.asr."""

from .evaluation.asr import decode_qwen_response, main, qwen_prompt, recognizer, whisper_prompt

__all__ = ['decode_qwen_response', 'main', 'qwen_prompt', 'recognizer', 'whisper_prompt']


if __name__ == "__main__":
    main()
