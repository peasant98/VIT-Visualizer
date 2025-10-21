"""
VIT-Visualizer: A comprehensive toolkit for visualizing Vision Transformer features.

This package provides tools for visualizing attention maps, feature maps, and embeddings
from various Vision Transformer models including DINOv2, CLIP, and others.
"""

from .models.dinov2 import DINOv2Model
from .models.clip import CLIPModel

__version__ = "0.1.0"
__all__ = ["DINOv2Model", "CLIPModel"]
