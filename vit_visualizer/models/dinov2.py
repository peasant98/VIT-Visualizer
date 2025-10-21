"""DINOv2 model wrapper for feature visualization."""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, List
from PIL import Image

from .base import BaseViTModel
from ..utils.image_processing import preprocess_image


class DINOv2Model(BaseViTModel):
    """
    Wrapper for DINOv2 Vision Transformer models.

    Supports multiple DINOv2 variants: small, base, large, and giant.
    Provides easy access to attention maps and features.
    """

    AVAILABLE_MODELS = {
        'dinov2_vits14': 'facebook/dinov2-small',
        'dinov2_vitb14': 'facebook/dinov2-base',
        'dinov2_vitl14': 'facebook/dinov2-large',
        'dinov2_vitg14': 'facebook/dinov2-giant',
    }

    def __init__(
        self,
        model_name: str = 'dinov2_vitb14',
        device: Optional[str] = None
    ):
        """
        Initialize DINOv2 model.

        Args:
            model_name: Name of the DINOv2 model variant
            device: Device to run the model on
        """
        super().__init__(device)
        self.model_name = model_name
        self.attention_maps = {}
        self.load_model(model_name)

    def load_model(self, model_name: str, **kwargs):
        """
        Load the specified DINOv2 model.

        Args:
            model_name: Name of the model to load
        """
        try:
            # Try loading from torch hub (original Meta model)
            self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        except Exception as e:
            print(f"Could not load from torch hub: {e}")
            # Fallback to Hugging Face transformers
            from transformers import AutoModel
            hf_model_name = self.AVAILABLE_MODELS.get(model_name, 'facebook/dinov2-base')
            self.model = AutoModel.from_pretrained(hf_model_name)

        self.model = self.model.to(self.device)
        self.model.eval()

        # Get model configuration
        if hasattr(self.model, 'patch_embed'):
            self.patch_size = self.model.patch_embed.patch_size[0] if isinstance(
                self.model.patch_embed.patch_size, tuple
            ) else self.model.patch_embed.patch_size
        else:
            self.patch_size = 14  # Default for DINOv2

        print(f"Loaded {model_name} on {self.device}")

    def preprocess(self, image) -> torch.Tensor:
        """
        Preprocess image for DINOv2.

        Args:
            image: PIL Image or path to image

        Returns:
            Preprocessed image tensor
        """
        # DINOv2 uses ImageNet normalization
        return preprocess_image(
            image,
            size=224,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            return_tensor=True
        )

    def _register_attention_hooks(self):
        """Register hooks to capture attention maps."""
        self.attention_maps = {}
        self.attention_hooks = []

        def get_attention(name):
            def hook(module, input, output):
                # DINOv2 attention blocks return (output, attention_weights)
                if isinstance(output, tuple) and len(output) > 1:
                    self.attention_maps[name] = output[1].detach()
                elif hasattr(module, 'attn_drop'):
                    # Some implementations store attention differently
                    pass
            return hook

        # Register hooks on attention blocks
        for name, module in self.model.named_modules():
            if 'attn' in name and hasattr(module, 'qkv'):
                handle = module.register_forward_hook(get_attention(name))
                self.attention_hooks.append(handle)

    def _remove_attention_hooks(self):
        """Remove attention hooks."""
        for hook in self.attention_hooks:
            hook.remove()
        self.attention_hooks = []

    @torch.no_grad()
    def get_attention_maps(
        self,
        image: torch.Tensor,
        layer: Optional[int] = None,
        head: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extract attention maps from DINOv2.

        Args:
            image: Preprocessed image tensor (1, C, H, W)
            layer: Specific layer index (None for all layers)
            head: Specific attention head (None for all heads)

        Returns:
            Attention maps tensor of shape:
                - All layers: (num_layers, num_heads, num_patches, num_patches)
                - Specific layer: (num_heads, num_patches, num_patches)
                - Specific head: (num_patches, num_patches)
        """
        self.model.eval()
        image = image.to(self.device)

        # Get attention from the model
        if hasattr(self.model, 'get_intermediate_layers'):
            # DINOv2 specific method
            outputs = self.model.get_intermediate_layers(
                image, n=1, return_class_token=True, reshape=False
            )
        else:
            # Generic forward pass with hooks
            self._register_attention_hooks()
            _ = self.model(image)
            self._remove_attention_hooks()

        # Extract attention maps using custom forward hook
        attention_maps = self._extract_attention_maps(image)

        if layer is not None:
            attention_maps = attention_maps[layer]
            if head is not None:
                attention_maps = attention_maps[head]

        return attention_maps

    def _extract_attention_maps(self, image: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract attention maps by modifying forward pass.

        Args:
            image: Input image tensor

        Returns:
            List of attention maps for each layer
        """
        attention_maps = []

        # Hook function to capture attention
        def hook_fn(module, input, output):
            attention_maps.append(output.detach())

        hooks = []

        # Register hooks on all attention blocks
        for name, module in self.model.named_modules():
            if 'attn' in name.lower() and 'drop' not in name.lower():
                # Try to find attention weight matrix
                if hasattr(module, 'get_attention_maps'):
                    hooks.append(module.register_forward_hook(hook_fn))

        # Forward pass
        self.model(image)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        # If no attention captured, compute manually
        if len(attention_maps) == 0:
            attention_maps = self._compute_attention_manually(image)

        return attention_maps

    def _compute_attention_manually(self, image: torch.Tensor) -> List[torch.Tensor]:
        """
        Manually compute attention maps from model layers.

        Args:
            image: Input image tensor

        Returns:
            List of attention maps
        """
        attention_list = []

        # Access transformer blocks
        if hasattr(self.model, 'blocks'):
            blocks = self.model.blocks
        elif hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'layer'):
            blocks = self.model.encoder.layer
        else:
            return attention_list

        # Get patch embeddings
        if hasattr(self.model, 'prepare_tokens'):
            x = self.model.prepare_tokens(image)
        elif hasattr(self.model, 'patch_embed'):
            x = self.model.patch_embed(image)
            if hasattr(self.model, 'pos_embed'):
                x = x + self.model.pos_embed
        else:
            return attention_list

        # Pass through blocks and collect attention
        for blk in blocks:
            # Store input
            residual = x

            # Attention computation
            if hasattr(blk, 'attn'):
                attn_module = blk.attn
                x_norm = blk.norm1(x) if hasattr(blk, 'norm1') else x

                # Compute Q, K, V
                B, N, C = x_norm.shape
                qkv = attn_module.qkv(x_norm).reshape(
                    B, N, 3, attn_module.num_heads, C // attn_module.num_heads
                ).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]

                # Compute attention weights
                attn = (q @ k.transpose(-2, -1)) * (C // attn_module.num_heads) ** -0.5
                attn = attn.softmax(dim=-1)
                attention_list.append(attn.detach())

                # Complete the forward pass
                x = (attn @ v).transpose(1, 2).reshape(B, N, C)
                x = attn_module.proj(x)
                x = residual + x

                # MLP
                x = x + blk.mlp(blk.norm2(x))
            else:
                # Skip if no attention module
                x = blk(x)

        return attention_list

    @torch.no_grad()
    def get_cls_token(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract the CLS token embedding.

        Args:
            image: Preprocessed image tensor

        Returns:
            CLS token embedding
        """
        self.model.eval()
        image = image.to(self.device)

        if hasattr(self.model, 'forward_features'):
            features = self.model.forward_features(image)
            cls_token = features[:, 0]  # First token is CLS
        else:
            output = self.model(image)
            if isinstance(output, dict) and 'last_hidden_state' in output:
                cls_token = output['last_hidden_state'][:, 0]
            else:
                cls_token = output[:, 0] if output.dim() > 1 else output

        return cls_token

    @torch.no_grad()
    def get_patch_tokens(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract patch token embeddings.

        Args:
            image: Preprocessed image tensor

        Returns:
            Patch token embeddings (excluding CLS token)
        """
        self.model.eval()
        image = image.to(self.device)

        if hasattr(self.model, 'forward_features'):
            features = self.model.forward_features(image)
            patch_tokens = features[:, 1:]  # Exclude CLS token
        else:
            output = self.model(image)
            if isinstance(output, dict) and 'last_hidden_state' in output:
                patch_tokens = output['last_hidden_state'][:, 1:]
            else:
                patch_tokens = output[:, 1:] if output.dim() > 1 else output

        return patch_tokens

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Full forward pass with feature extraction.

        Args:
            image: Preprocessed image tensor

        Returns:
            Dictionary containing all extracted features
        """
        self.model.eval()
        image = image.to(self.device)

        # Get all features
        cls_token = self.get_cls_token(image)
        patch_tokens = self.get_patch_tokens(image)
        attention_maps = self.get_attention_maps(image)

        return {
            'cls_token': cls_token,
            'patch_tokens': patch_tokens,
            'attention_maps': attention_maps,
        }
