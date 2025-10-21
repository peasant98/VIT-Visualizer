"""Setup script for VIT-Visualizer."""

from setuptools import setup, find_packages
from pathlib import Path

# Read the contents of README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="vit-visualizer",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A comprehensive toolkit for visualizing Vision Transformer features",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/VIT-Visualizer",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Visualization",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.30.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "pillow>=9.5.0",
        "scikit-learn>=1.2.0",
        "opencv-python>=4.7.0",
        "gradio>=4.0.0",
        "einops>=0.7.0",
        "timm>=0.9.0",
        "ftfy>=6.1.0",
        "scipy>=1.10.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "isort>=5.10.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "vit-visualizer-demo=demo.app:main",
        ],
    },
    keywords=[
        "vision transformer",
        "visualization",
        "attention",
        "deep learning",
        "computer vision",
        "dinov2",
        "clip",
        "interpretability",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/VIT-Visualizer/issues",
        "Source": "https://github.com/yourusername/VIT-Visualizer",
        "Documentation": "https://github.com/yourusername/VIT-Visualizer#readme",
    },
)
