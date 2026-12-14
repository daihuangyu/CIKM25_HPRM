"""Compatibility entry point for hprm.evaluation.metrics."""

from .evaluation.metrics import edit_distance, main, mentions, ratio, tokens

__all__ = ['edit_distance', 'main', 'mentions', 'ratio', 'tokens']


if __name__ == "__main__":
    main()
