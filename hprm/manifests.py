"""Compatibility entry point for hprm.data.manifests."""

from .data.manifests import load_matrix, read_rows, rebase_paths, write_rows

__all__ = ['load_matrix', 'read_rows', 'rebase_paths', 'write_rows']
