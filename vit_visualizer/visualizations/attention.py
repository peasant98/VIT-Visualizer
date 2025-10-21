"""Attention map visualization functions."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Union, List
from PIL import Image
import cv2

from ..utils.image_processing import prepare_overlay


def visualize_attention_map(
    attention: torch.Tensor,
    image: Optional[torch.Tensor] = None,
    threshold: float = 0.6,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> Image.Image:
    """
    Visualize a single attention map.

    Args:
        attention: Attention tensor (H, W) or (num_patches, num_patches)
        image: Original image tensor (optional)
        threshold: Threshold for attention visualization
        save_path: Path to save the figure
        figsize: Figure size

    Returns:
        PIL Image of the visualization
    """
    attention = attention.cpu().numpy()

    # If attention is patch-to-patch, take attention to CLS token or mean
    if attention.ndim == 2:
        if attention.shape[0] == attention.shape[1]:
            # Take attention from CLS token to patches
            attention = attention[0, 1:]  # Exclude CLS to CLS
            # Reshape to spatial grid
            grid_size = int(np.sqrt(len(attention)))
            attention = attention.reshape(grid_size, grid_size)
        else:
            raise ValueError("Unexpected attention shape")

    # Normalize attention
    attention = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)

    # Create figure
    if image is not None:
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Plot original image
        from ..utils.image_processing import tensor_to_image, denormalize_image
        img_display = tensor_to_image(denormalize_image(image.squeeze(0)))
        axes[0].imshow(img_display)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        # Plot attention overlay
        overlay = prepare_overlay(image.squeeze(0), attention, alpha=0.6)
        axes[1].imshow(overlay)
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        im = ax.imshow(attention, cmap='hot', interpolation='bilinear')
        ax.set_title('Attention Map')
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


def visualize_attention_heads(
    attention: torch.Tensor,
    image: Optional[torch.Tensor] = None,
    num_heads: Optional[int] = None,
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None
) -> Image.Image:
    """
    Visualize attention from multiple heads.

    Args:
        attention: Attention tensor (num_heads, num_patches, num_patches)
        image: Original image tensor (optional)
        num_heads: Number of heads to visualize (None for all)
        save_path: Path to save the figure
        figsize: Figure size (auto-computed if None)

    Returns:
        PIL Image of the visualization
    """
    attention = attention.cpu().numpy()

    if attention.ndim != 3:
        raise ValueError(f"Expected 3D attention tensor, got {attention.ndim}D")

    n_heads = attention.shape[0]
    if num_heads is not None:
        n_heads = min(num_heads, n_heads)
        attention = attention[:n_heads]

    # Compute grid size
    n_cols = min(4, n_heads)
    n_rows = (n_heads + n_cols - 1) // n_cols

    if figsize is None:
        figsize = (n_cols * 4, n_rows * 4)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_heads == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx in range(n_heads):
        attn_head = attention[idx]

        # Take attention from CLS token
        attn_map = attn_head[0, 1:]  # Exclude CLS to CLS

        # Reshape to spatial grid
        grid_size = int(np.sqrt(len(attn_map)))
        attn_map = attn_map.reshape(grid_size, grid_size)

        # Normalize
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

        # Plot
        if image is not None:
            from ..utils.image_processing import tensor_to_image, denormalize_image
            img_np = np.array(tensor_to_image(denormalize_image(image.squeeze(0))))
            # Resize attention map
            attn_resized = cv2.resize(attn_map, (img_np.shape[1], img_np.shape[0]))
            attn_colored = cv2.applyColorMap(np.uint8(255 * attn_resized), cv2.COLORMAP_JET)
            attn_colored = cv2.cvtColor(attn_colored, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(img_np, 0.5, attn_colored, 0.5, 0)
            axes[idx].imshow(overlay)
        else:
            axes[idx].imshow(attn_map, cmap='hot', interpolation='bilinear')

        axes[idx].set_title(f'Head {idx}')
        axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(n_heads, len(axes)):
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


def visualize_attention_rollout(
    attention_maps: Union[torch.Tensor, List[torch.Tensor]],
    image: Optional[torch.Tensor] = None,
    start_layer: int = 0,
    discard_ratio: float = 0.9,
    head_fusion: str = 'mean',
    save_path: Optional[str] = None
) -> Image.Image:
    """
    Visualize attention rollout across layers.

    This method aggregates attention across multiple layers to show
    which parts of the image the model focuses on.

    Args:
        attention_maps: List or tensor of attention maps from all layers
        image: Original image tensor (optional)
        start_layer: Layer to start rollout from
        discard_ratio: Ratio of lowest attention values to discard
        head_fusion: How to combine attention heads ('mean', 'max', 'min')
        save_path: Path to save the figure

    Returns:
        PIL Image of the visualization
    """
    if isinstance(attention_maps, list):
        attention_maps = torch.stack(attention_maps)

    # attention_maps shape: (num_layers, num_heads, num_patches, num_patches)
    num_layers = attention_maps.shape[0]
    num_heads = attention_maps.shape[1]
    num_patches = attention_maps.shape[2]

    # Fuse attention heads
    if head_fusion == 'mean':
        attention_maps = attention_maps.mean(dim=1)
    elif head_fusion == 'max':
        attention_maps = attention_maps.max(dim=1)[0]
    elif head_fusion == 'min':
        attention_maps = attention_maps.min(dim=1)[0]
    else:
        raise ValueError(f"Unknown head fusion method: {head_fusion}")

    # attention_maps shape: (num_layers, num_patches, num_patches)
    attention_maps = attention_maps.cpu().numpy()

    # Add identity matrix to attention
    residual_att = np.eye(num_patches)
    aug_att_mat = attention_maps + np.expand_dims(residual_att, 0)

    # Normalize rows
    aug_att_mat = aug_att_mat / aug_att_mat.sum(axis=-1, keepdims=True)

    # Discard lowest attentions
    for layer in range(num_layers):
        flat = aug_att_mat[layer].flatten()
        threshold_idx = int(len(flat) * discard_ratio)
        threshold = np.sort(flat)[threshold_idx]
        aug_att_mat[layer][aug_att_mat[layer] < threshold] = 0

    # Rollout: multiply attention matrices
    joint_attentions = aug_att_mat[start_layer]
    for layer in range(start_layer + 1, num_layers):
        joint_attentions = np.matmul(aug_att_mat[layer], joint_attentions)

    # Take attention from CLS token
    attention_rollout = joint_attentions[0, 1:]  # Exclude CLS

    # Reshape to spatial grid
    grid_size = int(np.sqrt(len(attention_rollout)))
    attention_rollout = attention_rollout.reshape(grid_size, grid_size)

    # Normalize
    attention_rollout = (attention_rollout - attention_rollout.min()) / \
                       (attention_rollout.max() - attention_rollout.min() + 1e-8)

    # Visualize
    if image is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        from ..utils.image_processing import tensor_to_image, denormalize_image
        img_display = tensor_to_image(denormalize_image(image.squeeze(0)))
        axes[0].imshow(img_display)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        overlay = prepare_overlay(image.squeeze(0), attention_rollout, alpha=0.6)
        axes[1].imshow(overlay)
        axes[1].set_title('Attention Rollout')
        axes[1].axis('off')
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        im = ax.imshow(attention_rollout, cmap='hot', interpolation='bilinear')
        ax.set_title('Attention Rollout')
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


def visualize_layer_attention(
    attention_maps: Union[torch.Tensor, List[torch.Tensor]],
    layer_indices: Optional[List[int]] = None,
    image: Optional[torch.Tensor] = None,
    save_path: Optional[str] = None
) -> Image.Image:
    """
    Visualize attention from specific layers.

    Args:
        attention_maps: List or tensor of attention maps from all layers
        layer_indices: Indices of layers to visualize (None for evenly spaced)
        image: Original image tensor (optional)
        save_path: Path to save the figure

    Returns:
        PIL Image of the visualization
    """
    if isinstance(attention_maps, list):
        attention_maps = torch.stack(attention_maps)

    num_layers = attention_maps.shape[0]

    if layer_indices is None:
        # Select 4 evenly spaced layers
        layer_indices = np.linspace(0, num_layers - 1, min(4, num_layers), dtype=int).tolist()

    n_layers = len(layer_indices)
    fig, axes = plt.subplots(1, n_layers, figsize=(n_layers * 4, 4))
    if n_layers == 1:
        axes = [axes]

    for idx, layer_idx in enumerate(layer_indices):
        # Get attention for this layer (average over heads)
        attn = attention_maps[layer_idx].mean(dim=0).cpu().numpy()

        # Take attention from CLS token
        attn_map = attn[0, 1:]

        # Reshape to spatial grid
        grid_size = int(np.sqrt(len(attn_map)))
        attn_map = attn_map.reshape(grid_size, grid_size)

        # Normalize
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

        # Plot
        if image is not None:
            from ..utils.image_processing import tensor_to_image, denormalize_image
            img_np = np.array(tensor_to_image(denormalize_image(image.squeeze(0))))
            attn_resized = cv2.resize(attn_map, (img_np.shape[1], img_np.shape[0]))
            attn_colored = cv2.applyColorMap(np.uint8(255 * attn_resized), cv2.COLORMAP_JET)
            attn_colored = cv2.cvtColor(attn_colored, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(img_np, 0.5, attn_colored, 0.5, 0)
            axes[idx].imshow(overlay)
        else:
            axes[idx].imshow(attn_map, cmap='hot', interpolation='bilinear')

        axes[idx].set_title(f'Layer {layer_idx}')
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
