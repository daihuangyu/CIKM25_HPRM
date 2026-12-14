"""Compatibility entry point for hprm.retrieval.model."""

from .retrieval.model import SimpleCNN, image_tensor, load_model, similarity, similarity_image

__all__ = ['SimpleCNN', 'image_tensor', 'load_model', 'similarity', 'similarity_image']
