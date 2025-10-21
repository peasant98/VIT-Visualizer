"""
Example script for visualizing DINOv2 features.

This script demonstrates:
1. Loading a DINOv2 model
2. Processing an image
3. Visualizing attention maps
4. Visualizing patch embeddings
5. Saving visualizations
"""

import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vit_visualizer.models.dinov2 import DINOv2Model
from vit_visualizer.visualizations.attention import (
    visualize_attention_map,
    visualize_attention_heads,
    visualize_attention_rollout,
)
from vit_visualizer.visualizations.features import (
    visualize_patch_embeddings,
    visualize_patch_similarity,
)
from vit_visualizer.utils.image_processing import load_image


def main():
    # Configuration
    image_path = "path/to/your/image.jpg"  # Change this to your image path
    model_name = "dinov2_vitb14"  # Options: dinov2_vits14, dinov2_vitb14, dinov2_vitl14
    output_dir = "outputs"

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading DINOv2 model: {model_name}")
    model = DINOv2Model(model_name=model_name)

    # Load and preprocess image
    print(f"Loading image: {image_path}")
    image = load_image(image_path)
    img_tensor = model.preprocess(image).unsqueeze(0)

    print("Extracting attention maps...")
    attention_maps = model.get_attention_maps(img_tensor)
    print(f"Got attention from {len(attention_maps)} layers")

    # Visualize attention from last layer
    print("Visualizing attention map (last layer)...")
    attn_vis = visualize_attention_map(
        attention_maps[-1],
        img_tensor,
        save_path=os.path.join(output_dir, "dinov2_attention_last_layer.png")
    )

    # Visualize attention heads
    print("Visualizing attention heads...")
    heads_vis = visualize_attention_heads(
        attention_maps[-1],
        img_tensor,
        num_heads=8,
        save_path=os.path.join(output_dir, "dinov2_attention_heads.png")
    )

    # Visualize attention rollout
    print("Visualizing attention rollout...")
    rollout_vis = visualize_attention_rollout(
        attention_maps,
        img_tensor,
        save_path=os.path.join(output_dir, "dinov2_attention_rollout.png")
    )

    # Get patch embeddings
    print("Extracting patch embeddings...")
    patch_embeddings = model.get_patch_tokens(img_tensor)

    # Visualize patch embeddings with PCA
    print("Visualizing patch embeddings (PCA)...")
    pca_vis = visualize_patch_embeddings(
        patch_embeddings,
        img_tensor,
        method='pca',
        save_path=os.path.join(output_dir, "dinov2_patch_embeddings_pca.png")
    )

    # Visualize patch similarity
    print("Visualizing patch similarity...")
    similarity_vis = visualize_patch_similarity(
        patch_embeddings,
        image=img_tensor,
        save_path=os.path.join(output_dir, "dinov2_patch_similarity.png")
    )

    # Get CLS token
    print("Extracting CLS token...")
    cls_token = model.get_cls_token(img_tensor)
    print(f"CLS token shape: {cls_token.shape}")
    print(f"CLS token norm: {cls_token.norm().item():.4f}")

    print(f"\nAll visualizations saved to: {output_dir}/")
    print("Done!")


if __name__ == "__main__":
    # Example usage with a sample image URL
    print("DINOv2 Visualization Example")
    print("=" * 50)

    # You can download a sample image first
    print("\nTo use this script:")
    print("1. Install required packages: pip install -r requirements.txt")
    print("2. Update 'image_path' variable with your image path")
    print("3. Run: python examples/visualize_dinov2.py")

    # Uncomment below to run with your image
    # main()
