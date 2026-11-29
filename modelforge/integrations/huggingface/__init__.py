"""Hugging Face metadata and explicit-download integration, never executes repository code."""
from .catalog import HuggingFaceCatalog, HuggingFaceError

__all__ = ['HuggingFaceCatalog', 'HuggingFaceError']
