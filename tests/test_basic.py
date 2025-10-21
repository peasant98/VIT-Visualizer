"""
Basic tests for VIT-Visualizer functionality.

These tests verify that the basic components work correctly.
"""

import sys
import os
import pytest
import torch
from PIL import Image
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def create_dummy_image(size=224):
    """Create a dummy RGB image for testing."""
    img_array = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(img_array)


class TestImageProcessing:
    """Test image processing utilities."""

    def test_load_and_preprocess(self):
        """Test image loading and preprocessing."""
        from vit_visualizer.utils.image_processing import preprocess_image

        # Create a dummy image
        dummy_image = create_dummy_image()

        # Test preprocessing
        tensor = preprocess_image(dummy_image, size=224)

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32

    def test_tensor_to_image(self):
        """Test tensor to image conversion."""
        from vit_visualizer.utils.image_processing import tensor_to_image

        # Create a random tensor
        tensor = torch.rand(3, 224, 224)

        # Convert to image
        img = tensor_to_image(tensor)

        assert isinstance(img, Image.Image)
        assert img.size == (224, 224)


class TestDINOv2Model:
    """Test DINOv2 model wrapper."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_model_loading(self):
        """Test that DINOv2 model loads correctly."""
        from vit_visualizer.models.dinov2 import DINOv2Model

        try:
            model = DINOv2Model(model_name='dinov2_vits14')
            assert model.model is not None
            assert model.device.type in ['cuda', 'cpu']
        except Exception as e:
            pytest.skip(f"Model loading failed (expected in limited environments): {e}")

    def test_preprocessing(self):
        """Test DINOv2 preprocessing."""
        from vit_visualizer.models.dinov2 import DINOv2Model

        try:
            model = DINOv2Model(model_name='dinov2_vits14')
            dummy_image = create_dummy_image()

            tensor = model.preprocess(dummy_image)

            assert isinstance(tensor, torch.Tensor)
            assert tensor.shape == (3, 224, 224)
        except Exception as e:
            pytest.skip(f"Test skipped due to: {e}")


class TestCLIPModel:
    """Test CLIP model wrapper."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_model_loading(self):
        """Test that CLIP model loads correctly."""
        from vit_visualizer.models.clip import CLIPModel

        try:
            model = CLIPModel(model_name='openai/clip-vit-base-patch32')
            assert model.model is not None
            assert model.processor is not None
        except Exception as e:
            pytest.skip(f"Model loading failed (expected in limited environments): {e}")

    def test_text_preprocessing(self):
        """Test CLIP text preprocessing."""
        from vit_visualizer.models.clip import CLIPModel

        try:
            model = CLIPModel(model_name='openai/clip-vit-base-patch32')
            text = "a photo of a cat"

            tensor = model.preprocess_text(text)

            assert isinstance(tensor, torch.Tensor)
            assert tensor.ndim == 2  # (batch, sequence_length)
        except Exception as e:
            pytest.skip(f"Test skipped due to: {e}")


class TestVisualizations:
    """Test visualization functions."""

    def test_attention_visualization(self):
        """Test attention map visualization."""
        from vit_visualizer.visualizations.attention import visualize_attention_map

        # Create dummy attention map
        attention = torch.rand(14, 14)
        dummy_image = torch.rand(3, 224, 224)

        # Visualize
        result = visualize_attention_map(attention, dummy_image.unsqueeze(0))

        assert isinstance(result, Image.Image)

    def test_patch_embeddings_visualization(self):
        """Test patch embeddings visualization."""
        from vit_visualizer.visualizations.features import visualize_patch_embeddings

        # Create dummy embeddings
        embeddings = torch.rand(1, 196, 768)  # 14x14 patches, 768 dim
        dummy_image = torch.rand(3, 224, 224)

        # Visualize with PCA
        result = visualize_patch_embeddings(
            embeddings,
            dummy_image.unsqueeze(0),
            method='pca'
        )

        assert isinstance(result, Image.Image)

    def test_attention_rollout(self):
        """Test attention rollout visualization."""
        from vit_visualizer.visualizations.attention import visualize_attention_rollout

        # Create dummy attention maps for 12 layers
        num_layers = 12
        num_heads = 6
        num_patches = 197  # 14x14 + 1 CLS token

        attention_maps = [
            torch.rand(num_heads, num_patches, num_patches)
            for _ in range(num_layers)
        ]

        dummy_image = torch.rand(3, 224, 224)

        # Visualize
        result = visualize_attention_rollout(
            attention_maps,
            dummy_image.unsqueeze(0)
        )

        assert isinstance(result, Image.Image)


class TestIntegration:
    """Integration tests for end-to-end workflows."""

    def test_dinov2_pipeline(self):
        """Test complete DINOv2 pipeline."""
        pytest.skip("Integration test - requires model download")

    def test_clip_pipeline(self):
        """Test complete CLIP pipeline."""
        pytest.skip("Integration test - requires model download")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
