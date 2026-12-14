"""Compatibility entry point for hprm.training.train."""

from .training.train import SimilarityDataset, main

__all__ = ['SimilarityDataset', 'main']


if __name__ == "__main__":
    main()
