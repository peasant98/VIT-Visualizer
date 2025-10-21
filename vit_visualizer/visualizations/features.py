"""Feature map and patch visualization functions."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
from PIL import Image
import cv2


def visualize_feature_maps(
    features: torch.Tensor,
    num_features: int = 16,
    normalize: bool = True,
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None
) -> Image.Image:
    """
    Visualize feature maps from a layer.

    Args:
        features: Feature tensor (batch, num_patches, hidden_dim) or (batch, height, width, channels)
        num_features: Number of feature channels to visualize
        normalize: Whether to normalize each feature map
        save_path: Path to save the figure
        figsize: Figure size (auto-computed if None)

    Returns:
        PIL Image of the visualization
    """
    features = features.squeeze(0).cpu().numpy()

    # Handle different feature shapes
    if features.ndim == 2:
        # (num_patches, hidden_dim) -> reshape to spatial
        num_patches, hidden_dim = features.shape
        grid_size = int(np.sqrt(num_patches))
        features = features.reshape(grid_size, grid_size, hidden_dim)
    elif features.ndim == 3:
        # (height, width, channels) or (num_patches, height, width)
        if features.shape[0] < features.shape[2]:  # Likely (patches, h, w)
            features = features.transpose(1, 2, 0)

    height, width, channels = features.shape
    num_features = min(num_features, channels)

    # Compute grid size
    n_cols = min(4, num_features)
    n_rows = (num_features + n_cols - 1) // n_cols

    if figsize is None:
        figsize = (n_cols * 3, n_rows * 3)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if num_features == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx in range(num_features):
        feature_map = features[:, :, idx]

        if normalize:
            feature_map = (feature_map - feature_map.min()) / \
                         (feature_map.max() - feature_map.min() + 1e-8)

        axes[idx].imshow(feature_map, cmap='viridis', interpolation='bilinear')
        axes[idx].set_title(f'Feature {idx}')
        axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(num_features, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def visualize_patch_embeddings(
    embeddings: torch.Tensor,
    image: Optional[torch.Tensor] = None,
    method: str = 'pca',
    save_path: Optional[str] = None
) -> Image.Image:
    """
    Visualize patch embeddings using dimensionality reduction.

    Args:
        embeddings: Patch embeddings (batch, num_patches, hidden_dim)
        image: Original image tensor (optional)
        method: Dimensionality reduction method ('pca' or 'tsne')
        save_path: Path to save the figure

    Returns:
        PIL Image of the visualization
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    embeddings = embeddings.squeeze(0).cpu().numpy()
    num_patches, hidden_dim = embeddings.shape
    grid_size = int(np.sqrt(num_patches))

    # Reduce to 3 dimensions for RGB visualization
    if method == 'pca':
        reducer = PCA(n_components=3)
    elif method == 'tsne':
        reducer = TSNE(n_components=3, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")

    reduced = reducer.fit_transform(embeddings)

    # Normalize to [0, 1]
    reduced = (reduced - reduced.min()) / (reduced.max() - reduced.min())

    # Reshape to spatial grid
    reduced_spatial = reduced.reshape(grid_size, grid_size, 3)

    # Create visualization
    if image is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        from ..utils.image_processing import tensor_to_image, denormalize_image
        img_display = tensor_to_image(denormalize_image(image.squeeze(0)))
        axes[0].imshow(img_display)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(reduced_spatial)
        axes[1].set_title(f'Patch Embeddings ({method.upper()})')
        axes[1].axis('off')
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(reduced_spatial)
        ax.set_title(f'Patch Embeddings ({method.upper()})')
        ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def visualize_patch_similarity(
    embeddings: torch.Tensor,
    patch_index: Optional[int] = None,
    image: Optional[torch.Tensor] = None,
    save_path: Optional[str] = None
) -> Image.Image:
    """
    Visualize similarity between patches.

    Args:
        embeddings: Patch embeddings (batch, num_patches, hidden_dim)
        patch_index: Index of reference patch (center if None)
        image: Original image tensor (optional)
        save_path: Path to save the figure

    Returns:
        PIL Image of the visualization
    """
    embeddings = embeddings.squeeze(0).cpu()
    num_patches, hidden_dim = embeddings.shape
    grid_size = int(np.sqrt(num_patches))

    # Normalize embeddings
    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)

    # Select reference patch
    if patch_index is None:
        patch_index = num_patches // 2  # Center patch

    # Compute similarity to reference patch
    reference = embeddings[patch_index:patch_index+1]
    similarity = (embeddings @ reference.T).squeeze()

    # Reshape to spatial grid
    similarity_map = similarity.reshape(grid_size, grid_size).numpy()

    # Create visualization
    if image is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        from ..utils.image_processing import tensor_to_image, denormalize_image
        img_display = tensor_to_image(denormalize_image(image.squeeze(0)))
        axes[0].imshow(img_display)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        # Mark reference patch
        img_with_marker = np.array(img_display)
        patch_h = img_with_marker.shape[0] // grid_size
        patch_w = img_with_marker.shape[1] // grid_size
        ref_row = patch_index // grid_size
        ref_col = patch_index % grid_size
        y1, y2 = ref_row * patch_h, (ref_row + 1) * patch_h
        x1, x2 = ref_col * patch_w, (ref_col + 1) * patch_w
        cv2.rectangle(img_with_marker, (x1, y1), (x2, y2), (255, 0, 0), 3)

        axes[1].imshow(img_with_marker)
        axes[1].set_title(f'Reference Patch (index {patch_index})')
        axes[1].axis('off')

        # Similarity map
        from ..utils.image_processing import prepare_overlay
        overlay = prepare_overlay(image.squeeze(0), similarity_map, alpha=0.6)
        axes[2].imshow(overlay)
        axes[2].set_title('Patch Similarity')
        axes[2].axis('off')
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        im = ax.imshow(similarity_map, cmap='hot', interpolation='bilinear')
        ax.set_title(f'Similarity to Patch {patch_index}')
        ax.axis('off')
        plt.colorbar(im, ax=ax)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def visualize_layer_features(
    layer_features: List[torch.Tensor],
    layer_indices: Optional[List[int]] = None,
    feature_index: int = 0,
    save_path: Optional[str] = None
) -> Image.Image:
    """
    Visualize how a specific feature evolves across layers.

    Args:
        layer_features: List of feature tensors from different layers
        layer_indices: Indices of layers to visualize (None for all)
        feature_index: Index of feature to track
        save_path: Path to save the figure

    Returns:
        PIL Image of the visualization
    """
    num_layers = len(layer_features)

    if layer_indices is None:
        layer_indices = list(range(0, num_layers, max(1, num_layers // 4)))

    n_layers = len(layer_indices)
    fig, axes = plt.subplots(1, n_layers, figsize=(n_layers * 3, 3))
    if n_layers == 1:
        axes = [axes]

    for idx, layer_idx in enumerate(layer_indices):
        features = layer_features[layer_idx].squeeze(0).cpu().numpy()

        # Handle different shapes
        if features.ndim == 2:
            num_patches, hidden_dim = features.shape
            grid_size = int(np.sqrt(num_patches))
            feature_map = features[:, feature_index].reshape(grid_size, grid_size)
        else:
            feature_map = features[:, :, feature_index]

        # Normalize
        feature_map = (feature_map - feature_map.min()) / \
                     (feature_map.max() - feature_map.min() + 1e-8)

        axes[idx].imshow(feature_map, cmap='viridis', interpolation='bilinear')
        axes[idx].set_title(f'Layer {layer_idx}')
        axes[idx].axis('off')

    plt.suptitle(f'Feature {feature_index} Evolution')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def visualize_cls_token_attention(
    attention: torch.Tensor,
    image: Optional[torch.Tensor] = None,
    save_path: Optional[str] = None
) -> Image.Image:
    """
    Visualize attention from CLS token to all patches.

    Args:
        attention: Attention tensor (num_heads, num_patches, num_patches)
                  or (num_patches, num_patches)
        image: Original image tensor (optional)
        save_path: Path to save the figure

    Returns:
        PIL Image of the visualization
    """
    attention = attention.cpu()

    # Average over heads if needed
    if attention.ndim == 3:
        attention = attention.mean(dim=0)

    # Get CLS token attention (first row, skip first element which is CLS to CLS)
    cls_attention = attention[0, 1:].numpy()

    # Reshape to spatial grid
    grid_size = int(np.sqrt(len(cls_attention)))
    attention_map = cls_attention.reshape(grid_size, grid_size)

    # Normalize
    attention_map = (attention_map - attention_map.min()) / \
                   (attention_map.max() - attention_map.min() + 1e-8)

    # Create visualization
    if image is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        from ..utils.image_processing import tensor_to_image, denormalize_image
        img_display = tensor_to_image(denormalize_image(image.squeeze(0)))
        axes[0].imshow(img_display)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        from ..utils.image_processing import prepare_overlay
        overlay = prepare_overlay(image.squeeze(0), attention_map, alpha=0.6)
        axes[1].imshow(overlay)
        axes[1].set_title('CLS Token Attention')
        axes[1].axis('off')
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        im = ax.imshow(attention_map, cmap='hot', interpolation='bilinear')
        ax.set_title('CLS Token Attention')
        ax.axis('off')
        plt.colorbar(im, ax=ax)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img
