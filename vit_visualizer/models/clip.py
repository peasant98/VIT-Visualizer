"""CLIP model wrapper for feature visualization."""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, List, Union
from PIL import Image
import numpy as np

from .base import BaseViTModel


class CLIPModel(BaseViTModel):
    """
    Wrapper for OpenAI CLIP Vision Transformer models.

    Supports multiple CLIP variants and provides access to both
    visual and textual features, attention maps, and embeddings.
    """

    AVAILABLE_MODELS = [
        'openai/clip-vit-base-patch32',
        'openai/clip-vit-base-patch16',
        'openai/clip-vit-large-patch14',
    ]

    def __init__(
        self,
        model_name: str = 'openai/clip-vit-base-patch32',
        device: Optional[str] = None
    ):
        """
        Initialize CLIP model.

        Args:
            model_name: Name of the CLIP model variant
            device: Device to run the model on
        """
        super().__init__(device)
        self.model_name = model_name
        self.processor = None
        self.load_model(model_name)

    def load_model(self, model_name: str, **kwargs):
        """
        Load the specified CLIP model.

        Args:
            model_name: Name of the model to load
        """
        from transformers import CLIPModel as HFCLIPModel, CLIPProcessor

        self.model = HFCLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        self.model = self.model.to(self.device)
        self.model.eval()

        # Get vision model
        self.vision_model = self.model.vision_model

        # Get configuration
        self.patch_size = self.vision_model.config.patch_size
        self.num_patches = (self.vision_model.config.image_size // self.patch_size) ** 2
        self.num_layers = self.vision_model.config.num_hidden_layers
        self.num_heads = self.vision_model.config.num_attention_heads

        print(f"Loaded {model_name} on {self.device}")
        print(f"Patch size: {self.patch_size}, Num patches: {self.num_patches}")

    def preprocess(self, image: Union[str, Image.Image]) -> torch.Tensor:
        """
        Preprocess image for CLIP.

        Args:
            image: PIL Image or path to image

        Returns:
            Preprocessed image tensor
        """
        if isinstance(image, str):
            from ..utils.image_processing import load_image
            image = load_image(image)

        inputs = self.processor(images=image, return_tensors="pt")
        return inputs['pixel_values']

    def preprocess_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """
        Preprocess text for CLIP.

        Args:
            text: Text string or list of text strings

        Returns:
            Preprocessed text tensor
        """
        inputs = self.processor(text=text, return_tensors="pt", padding=True)
        return inputs['input_ids']

    @torch.no_grad()
    def get_attention_maps(
        self,
        image: torch.Tensor,
        layer: Optional[int] = None,
        head: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extract attention maps from CLIP vision encoder.

        Args:
            image: Preprocessed image tensor (1, C, H, W)
            layer: Specific layer index (None for all layers)
            head: Specific attention head (None for all heads)

        Returns:
            Attention maps tensor
        """
        self.model.eval()
        image = image.to(self.device)

        # Get attention from vision model
        outputs = self.vision_model(
            pixel_values=image,
            output_attentions=True,
            return_dict=True
        )

        attention_maps = outputs.attentions  # Tuple of attention tensors

        if layer is not None:
            attention_maps = attention_maps[layer]
            if head is not None:
                attention_maps = attention_maps[0, head]  # (num_patches, num_patches)
            else:
                attention_maps = attention_maps[0]  # (num_heads, num_patches, num_patches)
        else:
            # Stack all layers: (num_layers, batch, num_heads, num_patches, num_patches)
            attention_maps = torch.stack(attention_maps)
            attention_maps = attention_maps[:, 0]  # Remove batch dimension

        return attention_maps

    @torch.no_grad()
    def get_image_features(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract image features from CLIP.

        Args:
            image: Preprocessed image tensor

        Returns:
            Image feature embeddings
        """
        self.model.eval()
        image = image.to(self.device)

        image_features = self.model.get_image_features(pixel_values=image)
        return image_features

    @torch.no_grad()
    def get_text_features(self, text: torch.Tensor) -> torch.Tensor:
        """
        Extract text features from CLIP.

        Args:
            text: Preprocessed text tensor

        Returns:
            Text feature embeddings
        """
        self.model.eval()
        text = text.to(self.device)

        text_features = self.model.get_text_features(input_ids=text)
        return text_features

    @torch.no_grad()
    def compute_similarity(
        self,
        image: torch.Tensor,
        texts: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute similarity between image and texts.

        Args:
            image: Preprocessed image tensor
            texts: List of text strings

        Returns:
            Tuple of (similarity_scores, probabilities)
        """
        self.model.eval()
        image = image.to(self.device)

        # Preprocess texts
        text_inputs = self.preprocess_text(texts).to(self.device)

        # Get features
        image_features = self.get_image_features(image)
        text_features = self.get_text_features(text_inputs)

        # Normalize features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Compute similarity
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

        return similarity[0], similarity[0]

    @torch.no_grad()
    def get_patch_embeddings(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract patch embeddings from CLIP vision encoder.

        Args:
            image: Preprocessed image tensor

        Returns:
            Patch embeddings (excluding CLS token)
        """
        self.model.eval()
        image = image.to(self.device)

        outputs = self.vision_model(
            pixel_values=image,
            output_hidden_states=True,
            return_dict=True
        )

        # Get last hidden state and remove CLS token
        hidden_states = outputs.last_hidden_state
        patch_embeddings = hidden_states[:, 1:, :]  # Remove CLS token

        return patch_embeddings

    @torch.no_grad()
    def get_all_layer_outputs(self, image: torch.Tensor) -> List[torch.Tensor]:
        """
        Get outputs from all transformer layers.

        Args:
            image: Preprocessed image tensor

        Returns:
            List of hidden states from each layer
        """
        self.model.eval()
        image = image.to(self.device)

        outputs = self.vision_model(
            pixel_values=image,
            output_hidden_states=True,
            return_dict=True
        )

        return list(outputs.hidden_states)

    @torch.no_grad()
    def visualize_text_relevance(
        self,
        image: torch.Tensor,
        text: str,
        layer: int = -1
    ) -> np.ndarray:
        """
        Compute relevance map between image patches and text.

        Args:
            image: Preprocessed image tensor
            text: Text query
            layer: Layer to use for relevance computation

        Returns:
            Relevance map as numpy array
        """
        self.model.eval()
        image = image.to(self.device)

        # Get patch embeddings
        patch_embeddings = self.get_patch_embeddings(image)  # (1, num_patches, hidden_dim)

        # Get text features
        text_inputs = self.preprocess_text(text).to(self.device)
        text_features = self.get_text_features(text_inputs)  # (1, hidden_dim)

        # Compute similarity between each patch and text
        patch_embeddings = patch_embeddings / patch_embeddings.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Compute relevance
        relevance = (patch_embeddings @ text_features.T).squeeze()  # (num_patches,)

        # Reshape to spatial dimensions
        num_patches_side = int(np.sqrt(self.num_patches))
        relevance_map = relevance.reshape(num_patches_side, num_patches_side)

        return relevance_map.cpu().numpy()

    @torch.no_grad()
    def forward(
        self,
        image: torch.Tensor,
        text: Optional[Union[str, List[str]]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass with feature extraction.

        Args:
            image: Preprocessed image tensor
            text: Optional text for multimodal features

        Returns:
            Dictionary containing all extracted features
        """
        self.model.eval()
        image = image.to(self.device)

        # Get visual features
        image_features = self.get_image_features(image)
        patch_embeddings = self.get_patch_embeddings(image)
        attention_maps = self.get_attention_maps(image)

        result = {
            'image_features': image_features,
            'patch_embeddings': patch_embeddings,
            'attention_maps': attention_maps,
        }

        # Add text features if provided
        if text is not None:
            text_inputs = self.preprocess_text(text).to(self.device)
            text_features = self.get_text_features(text_inputs)
            similarity, probs = self.compute_similarity(image, text if isinstance(text, list) else [text])

            result['text_features'] = text_features
            result['similarity'] = similarity
            result['probabilities'] = probs

        return result
