"""
Example script for visualizing CLIP features.

This script demonstrates:
1. Loading a CLIP model
2. Processing an image and text
3. Computing text-image similarity
4. Visualizing attention maps
5. Visualizing text relevance maps
"""

import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vit_visualizer.models.clip import CLIPModel
from vit_visualizer.visualizations.attention import (
    visualize_attention_map,
    visualize_attention_rollout,
)
from vit_visualizer.visualizations.features import (
    visualize_patch_embeddings,
)
from vit_visualizer.utils.image_processing import load_image, prepare_overlay


def main():
    # Configuration
    image_path = "path/to/your/image.jpg"  # Change this to your image path
    model_name = "openai/clip-vit-base-patch32"
    text_queries = [
        "a photo of a dog",
        "a photo of a cat",
        "a photo of a bird",
        "a photo of a car",
        "a photo of a person"
    ]
    output_dir = "outputs"

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading CLIP model: {model_name}")
    model = CLIPModel(model_name=model_name)

    # Load and preprocess image
    print(f"Loading image: {image_path}")
    image = load_image(image_path)
    img_tensor = model.preprocess(image).unsqueeze(0)

    # Compute text-image similarity
    print("\nComputing text-image similarity...")
    similarity, probs = model.compute_similarity(img_tensor, text_queries)

    print("\nText-Image Similarity Scores:")
    for text, prob in zip(text_queries, probs):
        print(f"  {text}: {prob.item():.4f}")

    # Get image features
    print("\nExtracting image features...")
    image_features = model.get_image_features(img_tensor)
    print(f"Image features shape: {image_features.shape}")

    # Get attention maps
    print("\nExtracting attention maps...")
    attention_maps = model.get_attention_maps(img_tensor)
    print(f"Got attention from {len(attention_maps)} layers")

    # Visualize attention rollout
    print("Visualizing attention rollout...")
    rollout_vis = visualize_attention_rollout(
        attention_maps,
        img_tensor,
        save_path=os.path.join(output_dir, "clip_attention_rollout.png")
    )

    # Get patch embeddings
    print("\nExtracting patch embeddings...")
    patch_embeddings = model.get_patch_embeddings(img_tensor)
    print(f"Patch embeddings shape: {patch_embeddings.shape}")

    # Visualize patch embeddings
    print("Visualizing patch embeddings (PCA)...")
    pca_vis = visualize_patch_embeddings(
        patch_embeddings,
        img_tensor,
        method='pca',
        save_path=os.path.join(output_dir, "clip_patch_embeddings_pca.png")
    )

    # Visualize text relevance for top matching text
    print("\nVisualizing text relevance...")
    top_idx = probs.argmax().item()
    top_text = text_queries[top_idx]
    print(f"Top matching text: {top_text}")

    relevance_map = model.visualize_text_relevance(img_tensor, top_text)

    # Create overlay
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    from vit_visualizer.utils.image_processing import tensor_to_image, denormalize_image
    img_display = tensor_to_image(denormalize_image(img_tensor.squeeze(0)))
    axes[0].imshow(img_display)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    overlay = prepare_overlay(img_tensor.squeeze(0), relevance_map, alpha=0.6)
    axes[1].imshow(overlay)
    axes[1].set_title(f'Relevance: "{top_text}"')
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "clip_text_relevance.png"), dpi=150)
    plt.close()

    print(f"\nAll visualizations saved to: {output_dir}/")
    print("Done!")


if __name__ == "__main__":
    # Example usage
    print("CLIP Visualization Example")
    print("=" * 50)

    print("\nTo use this script:")
    print("1. Install required packages: pip install -r requirements.txt")
    print("2. Update 'image_path' variable with your image path")
    print("3. Customize 'text_queries' as needed")
    print("4. Run: python examples/visualize_clip.py")

    # Uncomment below to run with your image
    # main()
