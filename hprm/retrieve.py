"""Compatibility entry point for hprm.retrieval.retrieve."""

from .retrieval.retrieve import main, rank_hotwords

__all__ = ['main', 'rank_hotwords']


if __name__ == "__main__":
    main()
