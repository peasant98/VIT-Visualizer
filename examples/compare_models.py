"""
Example script for comparing different Vision Transformer models.

This script compares DINOv2 and CLIP on the same image,
showing their different attention patterns and features.
"""

import torch
import sys
import os
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vit_visualizer.models.dinov2 import DINOv2Model
from vit_visualizer.models.clip import CLIPModel
from vit_visualizer.visualizations.attention import visualize_attention_rollout
from vit_visualizer.utils.image_processing import load_image, tensor_to_image, denormalize_image


def compare_attention(image_path, output_path="outputs/model_comparison.png"):
    """Compare attention patterns between DINOv2 and CLIP."""

    # Load models
    print("Loading models...")
    dinov2 = DINOv2Model(model_name='dinov2_vitb14')
    clip = CLIPModel(model_name='openai/clip-vit-base-patch32')

    # Load image
    print(f"Loading image: {image_path}")
    image = load_image(image_path)

    # Process with DINOv2
    print("Processing with DINOv2...")
    dinov2_tensor = dinov2.preprocess(image).unsqueeze(0)
    dinov2_attention = dinov2.get_attention_maps(dinov2_tensor)
    dinov2_vis = visualize_attention_rollout(dinov2_attention, dinov2_tensor)

    # Process with CLIP
    print("Processing with CLIP...")
    clip_tensor = clip.preprocess(image).unsqueeze(0)
    clip_attention = clip.get_attention_maps(clip_tensor)
    clip_vis = visualize_attention_rollout(clip_attention, clip_tensor)

    # Create comparison plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=14)
    axes[0].axis('off')

    # DINOv2 attention
    axes[1].imshow(dinov2_vis)
    axes[1].set_title('DINOv2 Attention Rollout', fontsize=14)
    axes[1].axis('off')

    # CLIP attention
    axes[2].imshow(clip_vis)
    axes[2].set_title('CLIP Attention Rollout', fontsize=14)
    axes[2].axis('off')

    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Comparison saved to: {output_path}")

    plt.close()


def compare_features(image_path, output_path="outputs/feature_comparison.png"):
    """Compare features between different model sizes."""

    # Load models of different sizes
    print("Loading DINOv2 models of different sizes...")
    models = {
        'DINOv2-Small': DINOv2Model(model_name='dinov2_vits14'),
        'DINOv2-Base': DINOv2Model(model_name='dinov2_vitb14'),
    }

    # Load image
    print(f"Loading image: {image_path}")
    image = load_image(image_path)

    # Create comparison
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(15, 5))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')

    # Process with each model
    for idx, (name, model) in enumerate(models.items(), 1):
        print(f"Processing with {name}...")
        img_tensor = model.preprocess(image).unsqueeze(0)
        attention = model.get_attention_maps(img_tensor)

        # Get last layer attention
        from vit_visualizer.visualizations.attention import visualize_attention_map
        vis = visualize_attention_map(attention[-1], img_tensor)

        axes[idx].imshow(vis)
        axes[idx].set_title(name, fontsize=12)
        axes[idx].axis('off')

    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Feature comparison saved to: {output_path}")

    plt.close()


if __name__ == "__main__":
    print("Model Comparison Example")
    print("=" * 50)

    print("\nTo use this script:")
    print("1. Install required packages: pip install -r requirements.txt")
    print("2. Update 'image_path' variable below")
    print("3. Run: python examples/compare_models.py")

    # Example usage (uncomment to run)
    # image_path = "path/to/your/image.jpg"
    # compare_attention(image_path)
    # compare_features(image_path)
