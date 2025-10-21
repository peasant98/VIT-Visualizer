"""Embedding visualization functions using dimensionality reduction."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Union
from PIL import Image


def visualize_embeddings_pca(
    embeddings: torch.Tensor,
    labels: Optional[List[str]] = None,
    n_components: int = 2,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Image.Image:
    """
    Visualize embeddings using PCA.

    Args:
        embeddings: Embedding tensor (num_samples, embedding_dim)
        labels: Optional labels for each embedding
        n_components: Number of PCA components (2 or 3)
        save_path: Path to save the figure
        figsize: Figure size

    Returns:
        PIL Image of the visualization
    """
    from sklearn.decomposition import PCA

    embeddings = embeddings.cpu().numpy()
    if embeddings.ndim > 2:
        embeddings = embeddings.reshape(embeddings.shape[0], -1)

    # Apply PCA
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(embeddings)

    # Create plot
    if n_components == 2:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        scatter = ax.scatter(reduced[:, 0], reduced[:, 1], alpha=0.6, s=50)

        if labels is not None:
            for i, label in enumerate(labels):
                ax.annotate(label, (reduced[i, 0], reduced[i, 1]),
                          fontsize=8, alpha=0.7)

        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax.set_title('PCA Visualization of Embeddings')
        ax.grid(True, alpha=0.3)

    elif n_components == 3:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(reduced[:, 0], reduced[:, 1], reduced[:, 2],
                           alpha=0.6, s=50)

        if labels is not None:
            for i, label in enumerate(labels):
                ax.text(reduced[i, 0], reduced[i, 1], reduced[i, 2],
                       label, fontsize=8, alpha=0.7)

        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.2%})')
        ax.set_title('PCA Visualization of Embeddings')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def visualize_embeddings_tsne(
    embeddings: torch.Tensor,
    labels: Optional[List[str]] = None,
    perplexity: int = 30,
    n_components: int = 2,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Image.Image:
    """
    Visualize embeddings using t-SNE.

    Args:
        embeddings: Embedding tensor (num_samples, embedding_dim)
        labels: Optional labels for each embedding
        perplexity: t-SNE perplexity parameter
        n_components: Number of t-SNE components (2 or 3)
        save_path: Path to save the figure
        figsize: Figure size

    Returns:
        PIL Image of the visualization
    """
    from sklearn.manifold import TSNE

    embeddings = embeddings.cpu().numpy()
    if embeddings.ndim > 2:
        embeddings = embeddings.reshape(embeddings.shape[0], -1)

    # Adjust perplexity if needed
    max_perplexity = (embeddings.shape[0] - 1) // 3
    perplexity = min(perplexity, max_perplexity)

    # Apply t-SNE
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    reduced = tsne.fit_transform(embeddings)

    # Create plot
    if n_components == 2:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        scatter = ax.scatter(reduced[:, 0], reduced[:, 1], alpha=0.6, s=50)

        if labels is not None:
            for i, label in enumerate(labels):
                ax.annotate(label, (reduced[i, 0], reduced[i, 1]),
                          fontsize=8, alpha=0.7)

        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.set_title('t-SNE Visualization of Embeddings')
        ax.grid(True, alpha=0.3)

    elif n_components == 3:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(reduced[:, 0], reduced[:, 1], reduced[:, 2],
                           alpha=0.6, s=50)

        if labels is not None:
            for i, label in enumerate(labels):
                ax.text(reduced[i, 0], reduced[i, 1], reduced[i, 2],
                       label, fontsize=8, alpha=0.7)

        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.set_zlabel('t-SNE 3')
        ax.set_title('t-SNE Visualization of Embeddings')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def visualize_embedding_clusters(
    embeddings: torch.Tensor,
    n_clusters: int = 5,
    method: str = 'kmeans',
    reduction: str = 'pca',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Image.Image:
    """
    Visualize embeddings with clustering.

    Args:
        embeddings: Embedding tensor (num_samples, embedding_dim)
        n_clusters: Number of clusters
        method: Clustering method ('kmeans' or 'dbscan')
        reduction: Dimensionality reduction method ('pca' or 'tsne')
        save_path: Path to save the figure
        figsize: Figure size

    Returns:
        PIL Image of the visualization
    """
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    embeddings_np = embeddings.cpu().numpy()
    if embeddings_np.ndim > 2:
        embeddings_np = embeddings_np.reshape(embeddings_np.shape[0], -1)

    # Clustering
    if method == 'kmeans':
        clusterer = KMeans(n_clusters=n_clusters, random_state=42)
    elif method == 'dbscan':
        clusterer = DBSCAN(eps=0.5, min_samples=5)
    else:
        raise ValueError(f"Unknown clustering method: {method}")

    labels = clusterer.fit_predict(embeddings_np)

    # Dimensionality reduction
    if reduction == 'pca':
        reducer = PCA(n_components=2)
    elif reduction == 'tsne':
        reducer = TSNE(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown reduction method: {reduction}")

    reduced = reducer.fit_transform(embeddings_np)

    # Create plot
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Plot clusters
    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for label, color in zip(unique_labels, colors):
        mask = labels == label
        ax.scatter(reduced[mask, 0], reduced[mask, 1],
                  c=[color], label=f'Cluster {label}',
                  alpha=0.6, s=50)

    ax.set_xlabel(f'{reduction.upper()} 1')
    ax.set_ylabel(f'{reduction.upper()} 2')
    ax.set_title(f'{method.upper()} Clustering of Embeddings')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def visualize_embedding_similarity(
    embeddings: torch.Tensor,
    labels: Optional[List[str]] = None,
    metric: str = 'cosine',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Image.Image:
    """
    Visualize similarity matrix of embeddings.

    Args:
        embeddings: Embedding tensor (num_samples, embedding_dim)
        labels: Optional labels for each embedding
        metric: Similarity metric ('cosine', 'euclidean', or 'dot')
        save_path: Path to save the figure
        figsize: Figure size

    Returns:
        PIL Image of the visualization
    """
    embeddings = embeddings.cpu()

    if embeddings.ndim > 2:
        embeddings = embeddings.reshape(embeddings.shape[0], -1)

    # Compute similarity matrix
    if metric == 'cosine':
        # Normalize embeddings
        embeddings_norm = embeddings / embeddings.norm(dim=1, keepdim=True)
        similarity = embeddings_norm @ embeddings_norm.T
    elif metric == 'dot':
        similarity = embeddings @ embeddings.T
    elif metric == 'euclidean':
        # Compute pairwise distances
        dists = torch.cdist(embeddings, embeddings, p=2)
        # Convert to similarity (higher = more similar)
        similarity = 1 / (1 + dists)
    else:
        raise ValueError(f"Unknown metric: {metric}")

    similarity = similarity.numpy()

    # Create plot
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    im = ax.imshow(similarity, cmap='viridis', aspect='auto')

    ax.set_title(f'{metric.capitalize()} Similarity Matrix')

    if labels is not None:
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)

    plt.colorbar(im, ax=ax, label='Similarity')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img


def plot_embedding_histogram(
    embeddings: torch.Tensor,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> Image.Image:
    """
    Plot histogram of embedding values.

    Args:
        embeddings: Embedding tensor
        save_path: Path to save the figure
        figsize: Figure size

    Returns:
        PIL Image of the visualization
    """
    embeddings = embeddings.cpu().numpy().flatten()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Histogram
    axes[0].hist(embeddings, bins=50, alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Embedding Value')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Embedding Value Distribution')
    axes[0].grid(True, alpha=0.3)

    # Box plot
    axes[1].boxplot(embeddings, vert=True)
    axes[1].set_ylabel('Embedding Value')
    axes[1].set_title('Embedding Value Statistics')
    axes[1].grid(True, alpha=0.3)

    # Add statistics text
    stats_text = f'Mean: {embeddings.mean():.3f}\n'
    stats_text += f'Std: {embeddings.std():.3f}\n'
    stats_text += f'Min: {embeddings.min():.3f}\n'
    stats_text += f'Max: {embeddings.max():.3f}'
    axes[1].text(1.1, embeddings.mean(), stats_text,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    # Convert to PIL Image
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close(fig)

    return img
