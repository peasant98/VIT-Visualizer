"""
Interactive Gradio demo for Vision Transformer visualization.

This demo allows users to:
- Upload images
- Select different ViT models (DINOv2, CLIP)
- Visualize attention maps, features, and embeddings
- Explore different visualization options
"""

import gradio as gr
import torch
import numpy as np
from PIL import Image
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vit_visualizer.models.dinov2 import DINOv2Model
from vit_visualizer.models.clip import CLIPModel
from vit_visualizer.visualizations.attention import (
    visualize_attention_map,
    visualize_attention_heads,
    visualize_attention_rollout,
)
from vit_visualizer.visualizations.features import (
    visualize_patch_embeddings,
    visualize_patch_similarity,
)


# Global model storage
models = {}


def load_model(model_type, model_name):
    """Load or retrieve cached model."""
    key = f"{model_type}_{model_name}"

    if key not in models:
        if model_type == "DINOv2":
            models[key] = DINOv2Model(model_name=model_name)
        elif model_type == "CLIP":
            models[key] = CLIPModel(model_name=model_name)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    return models[key]


def visualize_attention(image, model_type, model_name, visualization_type, layer_idx):
    """Main function for attention visualization."""
    try:
        # Load model
        model = load_model(model_type, model_name)

        # Preprocess image
        img_tensor = model.preprocess(image).unsqueeze(0)

        # Get attention maps
        attention_maps = model.get_attention_maps(img_tensor)

        # Select visualization
        if visualization_type == "Single Layer (Mean)":
            if layer_idx >= len(attention_maps):
                layer_idx = len(attention_maps) - 1
            attention = attention_maps[layer_idx]
            result = visualize_attention_map(attention, img_tensor)

        elif visualization_type == "Attention Heads":
            if layer_idx >= len(attention_maps):
                layer_idx = len(attention_maps) - 1
            attention = attention_maps[layer_idx]
            result = visualize_attention_heads(attention, img_tensor, num_heads=8)

        elif visualization_type == "Attention Rollout":
            result = visualize_attention_rollout(attention_maps, img_tensor)

        else:
            result = visualize_attention_map(attention_maps[-1], img_tensor)

        return result

    except Exception as e:
        return Image.new('RGB', (400, 400), color='white')


def visualize_features(image, model_type, model_name, visualization_type):
    """Main function for feature visualization."""
    try:
        # Load model
        model = load_model(model_type, model_name)

        # Preprocess image
        img_tensor = model.preprocess(image).unsqueeze(0)

        # Get features
        if visualization_type == "Patch Embeddings (PCA)":
            if hasattr(model, 'get_patch_tokens'):
                embeddings = model.get_patch_tokens(img_tensor)
            else:
                embeddings = model.get_patch_embeddings(img_tensor)
            result = visualize_patch_embeddings(embeddings, img_tensor, method='pca')

        elif visualization_type == "Patch Embeddings (t-SNE)":
            if hasattr(model, 'get_patch_tokens'):
                embeddings = model.get_patch_tokens(img_tensor)
            else:
                embeddings = model.get_patch_embeddings(img_tensor)
            result = visualize_patch_embeddings(embeddings, img_tensor, method='tsne')

        elif visualization_type == "Patch Similarity":
            if hasattr(model, 'get_patch_tokens'):
                embeddings = model.get_patch_tokens(img_tensor)
            else:
                embeddings = model.get_patch_embeddings(img_tensor)
            result = visualize_patch_similarity(embeddings, image=img_tensor)

        else:
            result = Image.new('RGB', (400, 400), color='white')

        return result

    except Exception as e:
        return Image.new('RGB', (400, 400), color='white')


def clip_text_similarity(image, model_name, text_queries):
    """Compute CLIP text-image similarity."""
    try:
        # Load CLIP model
        model = load_model("CLIP", model_name)

        # Preprocess image
        img_tensor = model.preprocess(image).unsqueeze(0)

        # Parse text queries
        queries = [q.strip() for q in text_queries.split(',')]

        # Compute similarity
        similarity, probs = model.compute_similarity(img_tensor, queries)

        # Create result text
        result = "Text-Image Similarity:\n\n"
        for query, prob in zip(queries, probs):
            result += f"{query}: {prob.item():.4f}\n"

        # Visualize relevance for first query
        relevance_map = model.visualize_text_relevance(img_tensor, queries[0])

        # Create visualization
        from vit_visualizer.utils.image_processing import prepare_overlay
        overlay = prepare_overlay(img_tensor.squeeze(0), relevance_map, alpha=0.6)

        return result, overlay

    except Exception as e:
        return f"Error: {str(e)}", Image.new('RGB', (400, 400), color='white')


# Create Gradio interface
with gr.Blocks(title="Vision Transformer Visualizer") as demo:
    gr.Markdown("""
    # Vision Transformer Visualizer

    Upload an image and explore various visualization techniques for Vision Transformers!

    Supported models:
    - **DINOv2**: Self-supervised ViT from Meta AI
    - **CLIP**: Contrastive language-image pretraining from OpenAI
    """)

    with gr.Tab("Attention Visualization"):
        with gr.Row():
            with gr.Column():
                attn_image = gr.Image(type="pil", label="Upload Image")
                attn_model_type = gr.Dropdown(
                    choices=["DINOv2", "CLIP"],
                    value="DINOv2",
                    label="Model Type"
                )
                attn_model_name = gr.Dropdown(
                    choices=["dinov2_vitb14", "dinov2_vits14", "dinov2_vitl14"],
                    value="dinov2_vitb14",
                    label="Model Name"
                )
                attn_vis_type = gr.Dropdown(
                    choices=[
                        "Single Layer (Mean)",
                        "Attention Heads",
                        "Attention Rollout"
                    ],
                    value="Attention Rollout",
                    label="Visualization Type"
                )
                attn_layer = gr.Slider(
                    minimum=0,
                    maximum=11,
                    value=11,
                    step=1,
                    label="Layer Index"
                )
                attn_button = gr.Button("Visualize Attention")

            with gr.Column():
                attn_output = gr.Image(label="Attention Visualization")

        attn_button.click(
            fn=visualize_attention,
            inputs=[attn_image, attn_model_type, attn_model_name, attn_vis_type, attn_layer],
            outputs=attn_output
        )

    with gr.Tab("Feature Visualization"):
        with gr.Row():
            with gr.Column():
                feat_image = gr.Image(type="pil", label="Upload Image")
                feat_model_type = gr.Dropdown(
                    choices=["DINOv2", "CLIP"],
                    value="DINOv2",
                    label="Model Type"
                )
                feat_model_name = gr.Dropdown(
                    choices=["dinov2_vitb14", "dinov2_vits14"],
                    value="dinov2_vitb14",
                    label="Model Name"
                )
                feat_vis_type = gr.Dropdown(
                    choices=[
                        "Patch Embeddings (PCA)",
                        "Patch Embeddings (t-SNE)",
                        "Patch Similarity"
                    ],
                    value="Patch Embeddings (PCA)",
                    label="Visualization Type"
                )
                feat_button = gr.Button("Visualize Features")

            with gr.Column():
                feat_output = gr.Image(label="Feature Visualization")

        feat_button.click(
            fn=visualize_features,
            inputs=[feat_image, feat_model_type, feat_model_name, feat_vis_type],
            outputs=feat_output
        )

    with gr.Tab("CLIP Text-Image Similarity"):
        with gr.Row():
            with gr.Column():
                clip_image = gr.Image(type="pil", label="Upload Image")
                clip_model_name = gr.Dropdown(
                    choices=[
                        "openai/clip-vit-base-patch32",
                        "openai/clip-vit-base-patch16",
                        "openai/clip-vit-large-patch14"
                    ],
                    value="openai/clip-vit-base-patch32",
                    label="CLIP Model"
                )
                clip_text = gr.Textbox(
                    label="Text Queries (comma-separated)",
                    placeholder="a dog, a cat, a bird",
                    value="a dog, a cat, a bird"
                )
                clip_button = gr.Button("Compute Similarity")

            with gr.Column():
                clip_text_output = gr.Textbox(label="Similarity Scores")
                clip_vis_output = gr.Image(label="Relevance Map")

        clip_button.click(
            fn=clip_text_similarity,
            inputs=[clip_image, clip_model_name, clip_text],
            outputs=[clip_text_output, clip_vis_output]
        )

    gr.Markdown("""
    ## About

    This tool visualizes the internal representations of Vision Transformers:

    - **Attention Maps**: Show which parts of the image the model focuses on
    - **Attention Rollout**: Aggregate attention across all layers
    - **Patch Embeddings**: Visualize learned patch representations
    - **CLIP Similarity**: Compare images with text descriptions

    Built with Gradio and PyTorch.
    """)


if __name__ == "__main__":
    demo.launch(share=True)
