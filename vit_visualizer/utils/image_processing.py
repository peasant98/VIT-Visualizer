"""Image processing utilities for Vision Transformers."""

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from typing import Union, Tuple, Optional


def load_image(image_path: str) -> Image.Image:
    """
    Load an image from file path.

    Args:
        image_path: Path to the image file

    Returns:
        PIL Image object
    """
    image = Image.open(image_path).convert('RGB')
    return image


def resize_image(
    image: Image.Image,
    size: Union[int, Tuple[int, int]],
    interpolation: int = Image.BILINEAR
) -> Image.Image:
    """
    Resize an image to the specified size.

    Args:
        image: PIL Image object
        size: Target size (int for square or tuple for (height, width))
        interpolation: Interpolation method

    Returns:
        Resized PIL Image
    """
    if isinstance(size, int):
        size = (size, size)
    return image.resize((size[1], size[0]), interpolation)


def normalize_image(
    image: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> torch.Tensor:
    """
    Normalize image tensor with given mean and std.

    Args:
        image: Image tensor (C, H, W)
        mean: Mean values for each channel
        std: Standard deviation values for each channel

    Returns:
        Normalized image tensor
    """
    normalize = transforms.Normalize(mean=mean, std=std)
    return normalize(image)


def preprocess_image(
    image: Union[str, Image.Image],
    size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    return_tensor: bool = True
) -> Union[torch.Tensor, Image.Image]:
    """
    Preprocess an image for Vision Transformer models.

    Args:
        image: Image path or PIL Image object
        size: Target size for the image
        mean: Mean values for normalization
        std: Standard deviation values for normalization
        return_tensor: Whether to return torch tensor or PIL Image

    Returns:
        Preprocessed image as tensor or PIL Image
    """
    if isinstance(image, str):
        image = load_image(image)

    # Define preprocessing transforms
    transform_list = [
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
    ]

    if return_tensor:
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    transform = transforms.Compose(transform_list)
    return transform(image)


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> torch.Tensor:
    """
    Denormalize an image tensor.

    Args:
        tensor: Normalized image tensor
        mean: Mean values used for normalization
        std: Standard deviation values used for normalization

    Returns:
        Denormalized image tensor
    """
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a tensor to PIL Image.

    Args:
        tensor: Image tensor (C, H, W) or (H, W, C)

    Returns:
        PIL Image
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    if tensor.shape[0] == 3:  # (C, H, W) -> (H, W, C)
        tensor = tensor.permute(1, 2, 0)

    tensor = tensor.cpu().numpy()
    tensor = np.clip(tensor * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(tensor)


def prepare_overlay(
    image: torch.Tensor,
    heatmap: np.ndarray,
    alpha: float = 0.6,
    colormap: int = None
) -> Image.Image:
    """
    Create an overlay of heatmap on the original image.

    Args:
        image: Original image tensor
        heatmap: Heatmap to overlay (H, W)
        alpha: Transparency of the heatmap
        colormap: OpenCV colormap to use (default: COLORMAP_JET)

    Returns:
        PIL Image with overlay
    """
    import cv2

    if colormap is None:
        colormap = cv2.COLORMAP_JET

    # Denormalize and convert image to numpy
    image_np = tensor_to_image(denormalize_image(image))
    image_np = np.array(image_np)

    # Resize heatmap to match image size
    heatmap = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Create overlay
    overlay = cv2.addWeighted(image_np, 1 - alpha, heatmap, alpha, 0)
    return Image.fromarray(overlay)
