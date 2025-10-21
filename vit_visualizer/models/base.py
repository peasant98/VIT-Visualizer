"""Base class for Vision Transformer models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn


class BaseViTModel(ABC):
    """
    Abstract base class for Vision Transformer models.

    This class provides a common interface for different ViT implementations
    and handles feature extraction and attention map computation.
    """

    def __init__(self, device: Optional[str] = None):
        """
        Initialize the base model.

        Args:
            device: Device to run the model on ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = None
        self.hooks = []

    @abstractmethod
    def load_model(self, model_name: str, **kwargs):
        """Load the specified model."""
        pass

    @abstractmethod
    def preprocess(self, image) -> torch.Tensor:
        """Preprocess image for the model."""
        pass

    def register_hooks(self):
        """Register forward hooks to capture intermediate activations."""
        self.activations = {}
        self.hooks = []

        def get_activation(name):
            def hook(model, input, output):
                if isinstance(output, tuple):
                    self.activations[name] = output[0].detach()
                else:
                    self.activations[name] = output.detach()
            return hook

        # Register hooks for each layer
        for name, module in self.model.named_modules():
            if 'attn' in name.lower() or 'attention' in name.lower():
                handle = module.register_forward_hook(get_activation(name))
                self.hooks.append(handle)

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = {}

    @torch.no_grad()
    def extract_features(
        self,
        image: torch.Tensor,
        layer: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Extract features from the model.

        Args:
            image: Preprocessed image tensor
            layer: Specific layer to extract features from (None for all)

        Returns:
            Dictionary containing extracted features
        """
        self.model.eval()
        image = image.to(self.device)

        # Register hooks to capture activations
        self.register_hooks()

        # Forward pass
        output = self.model(image)

        # Get activations
        features = {
            'output': output if isinstance(output, torch.Tensor) else output[0],
            'activations': self.activations.copy()
        }

        # Clean up hooks
        self.remove_hooks()

        return features

    @abstractmethod
    def get_attention_maps(
        self,
        image: torch.Tensor,
        layer: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extract attention maps from the model.

        Args:
            image: Preprocessed image tensor
            layer: Specific layer to extract attention from (None for all)

        Returns:
            Attention maps tensor
        """
        pass

    def get_patch_embeddings(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract patch embeddings from the first layer.

        Args:
            image: Preprocessed image tensor

        Returns:
            Patch embeddings tensor
        """
        self.model.eval()
        image = image.to(self.device)

        with torch.no_grad():
            # This is model-specific and should be overridden if needed
            if hasattr(self.model, 'patch_embed'):
                embeddings = self.model.patch_embed(image)
            else:
                raise NotImplementedError(
                    "Patch embedding extraction not implemented for this model"
                )

        return embeddings

    def __del__(self):
        """Cleanup hooks when object is deleted."""
        self.remove_hooks()
