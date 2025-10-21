# VIT-Visualizer

A comprehensive toolkit for visualizing Vision Transformer features with support for DINOv2, CLIP, and more. Includes an interactive demo!

<div align="center">

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

## Features

- **Multiple Model Support**: DINOv2 (all variants), CLIP (all variants)
- **Rich Visualizations**:
  - Attention maps and rollouts
  - Multi-head attention visualization
  - Patch embeddings (PCA, t-SNE)
  - Patch similarity analysis
  - Feature map visualization
  - Text-image relevance (CLIP)
- **Interactive Demo**: Web-based Gradio interface
- **Easy to Use**: Simple API with sensible defaults
- **Extensible**: Easy to add new models and visualization methods

## Installation

### Prerequisites

- Python 3.8 or higher
- PyTorch 2.0 or higher
- CUDA (optional, for GPU acceleration)

### Quick Install

```bash
# Clone the repository
git clone https://github.com/yourusername/VIT-Visualizer.git
cd VIT-Visualizer

# Install dependencies
pip install -r requirements.txt

# Optional: Install in development mode
pip install -e .
```

## Quick Start

### Interactive Demo

Launch the interactive Gradio demo:

```bash
python demo/app.py
```

This will start a web interface where you can:
- Upload images
- Select different models (DINOv2, CLIP)
- Visualize attention maps, features, and embeddings
- Compare text-image similarity with CLIP

### Python API

#### DINOv2 Example

```python
from vit_visualizer.models.dinov2 import DINOv2Model
from vit_visualizer.visualizations.attention import visualize_attention_rollout
from vit_visualizer.utils.image_processing import load_image

# Load model
model = DINOv2Model(model_name='dinov2_vitb14')

# Load and preprocess image
image = load_image('path/to/image.jpg')
img_tensor = model.preprocess(image).unsqueeze(0)

# Get attention maps
attention_maps = model.get_attention_maps(img_tensor)

# Visualize attention rollout
visualization = visualize_attention_rollout(attention_maps, img_tensor)
visualization.save('attention_rollout.png')
```

#### CLIP Example

```python
from vit_visualizer.models.clip import CLIPModel

# Load model
model = CLIPModel(model_name='openai/clip-vit-base-patch32')

# Preprocess image
img_tensor = model.preprocess('path/to/image.jpg').unsqueeze(0)

# Compute text-image similarity
texts = ["a dog", "a cat", "a bird"]
similarity, probs = model.compute_similarity(img_tensor, texts)

print("Similarity scores:")
for text, prob in zip(texts, probs):
    print(f"  {text}: {prob.item():.4f}")

# Visualize text relevance
relevance_map = model.visualize_text_relevance(img_tensor, texts[0])
```

## Supported Models

### DINOv2 (Meta AI)

Self-supervised Vision Transformers with excellent feature quality:

- `dinov2_vits14` - Small (22M parameters)
- `dinov2_vitb14` - Base (86M parameters)
- `dinov2_vitl14` - Large (304M parameters)
- `dinov2_vitg14` - Giant (1.1B parameters)

### CLIP (OpenAI)

Contrastive language-image models:

- `openai/clip-vit-base-patch32` - Base with 32×32 patches
- `openai/clip-vit-base-patch16` - Base with 16×16 patches
- `openai/clip-vit-large-patch14` - Large with 14×14 patches

## Visualization Types

### 1. Attention Maps

Visualize where the model focuses in the image:

```python
from vit_visualizer.visualizations.attention import visualize_attention_map

# Single layer attention
vis = visualize_attention_map(attention_maps[-1], img_tensor)
```

### 2. Attention Heads

See individual attention heads:

```python
from vit_visualizer.visualizations.attention import visualize_attention_heads

vis = visualize_attention_heads(attention_maps[-1], img_tensor, num_heads=8)
```

### 3. Attention Rollout

Aggregate attention across all layers:

```python
from vit_visualizer.visualizations.attention import visualize_attention_rollout

vis = visualize_attention_rollout(attention_maps, img_tensor)
```

### 4. Patch Embeddings

Visualize learned patch representations:

```python
from vit_visualizer.visualizations.features import visualize_patch_embeddings

embeddings = model.get_patch_tokens(img_tensor)
vis = visualize_patch_embeddings(embeddings, img_tensor, method='pca')
```

### 5. Patch Similarity

Show similarity between patches:

```python
from vit_visualizer.visualizations.features import visualize_patch_similarity

vis = visualize_patch_similarity(embeddings, image=img_tensor)
```

### 6. Text-Image Relevance (CLIP only)

Highlight image regions relevant to text:

```python
relevance_map = model.visualize_text_relevance(img_tensor, "a cute dog")
```

## Examples

Check out the `examples/` directory for complete working examples:

- `visualize_dinov2.py` - DINOv2 visualization examples
- `visualize_clip.py` - CLIP visualization examples
- `compare_models.py` - Compare different models

Run an example:

```bash
# Edit the image path in the example file first
python examples/visualize_dinov2.py
```

## Project Structure

```
VIT-Visualizer/
├── vit_visualizer/          # Main package
│   ├── models/              # Model wrappers
│   │   ├── base.py          # Base model class
│   │   ├── dinov2.py        # DINOv2 implementation
│   │   └── clip.py          # CLIP implementation
│   ├── visualizations/      # Visualization functions
│   │   ├── attention.py     # Attention visualizations
│   │   ├── features.py      # Feature visualizations
│   │   └── embeddings.py    # Embedding visualizations
│   └── utils/               # Utility functions
│       └── image_processing.py
├── demo/                    # Interactive demo
│   └── app.py              # Gradio app
├── examples/               # Example scripts
│   ├── visualize_dinov2.py
│   ├── visualize_clip.py
│   └── compare_models.py
├── tests/                  # Unit tests
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## API Reference

### Models

#### DINOv2Model

```python
model = DINOv2Model(model_name='dinov2_vitb14', device='cuda')
model.get_attention_maps(image, layer=None, head=None)
model.get_cls_token(image)
model.get_patch_tokens(image)
```

#### CLIPModel

```python
model = CLIPModel(model_name='openai/clip-vit-base-patch32', device='cuda')
model.get_attention_maps(image, layer=None, head=None)
model.get_image_features(image)
model.get_text_features(text)
model.compute_similarity(image, texts)
model.visualize_text_relevance(image, text)
```

### Visualization Functions

All visualization functions return PIL Images and support optional `save_path` parameter.

See the [full API documentation](docs/API.md) for more details.

## Advanced Usage

### Custom Models

You can extend the base class to add your own Vision Transformer models:

```python
from vit_visualizer.models.base import BaseViTModel

class MyCustomViT(BaseViTModel):
    def load_model(self, model_name, **kwargs):
        # Load your model
        pass

    def preprocess(self, image):
        # Preprocess image
        pass

    def get_attention_maps(self, image, layer=None):
        # Extract attention maps
        pass
```

### Batch Processing

Process multiple images efficiently:

```python
import torch
from pathlib import Path

model = DINOv2Model('dinov2_vitb14')
image_dir = Path('images/')

for image_path in image_dir.glob('*.jpg'):
    img_tensor = model.preprocess(str(image_path)).unsqueeze(0)
    attention = model.get_attention_maps(img_tensor)
    # Process attention...
```

## Performance Tips

- **GPU Acceleration**: Models automatically use CUDA if available
- **Batch Processing**: Process multiple images together when possible
- **Model Caching**: Models are loaded once and reused in the demo
- **Image Resolution**: Smaller images process faster; default is 224×224

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this tool in your research, please cite:

```bibtex
@software{vit_visualizer,
  title = {VIT-Visualizer: A Toolkit for Vision Transformer Visualization},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/VIT-Visualizer}
}
```

## Acknowledgments

- [DINOv2](https://github.com/facebookresearch/dinov2) by Meta AI
- [CLIP](https://github.com/openai/CLIP) by OpenAI
- [Gradio](https://gradio.app/) for the interactive demo framework
- Inspired by various attention visualization techniques in the literature

## Troubleshooting

### Common Issues

**Issue**: Out of memory errors
**Solution**: Use a smaller model variant or reduce image resolution

**Issue**: Slow processing
**Solution**: Ensure CUDA is available and being used

**Issue**: Model download fails
**Solution**: Check internet connection; models are downloaded from HuggingFace Hub

For more issues, please check the [Issues](https://github.com/yourusername/VIT-Visualizer/issues) page.

## Roadmap

- [ ] Add more models (MAE, DEIT, BEiT)
- [ ] Support for video visualization
- [ ] Interactive attention editing
- [ ] Comparison tools for multiple images
- [ ] Export to various formats (GIF, video)
- [ ] Mobile-friendly demo

## Contact

For questions or feedback, please open an issue or contact [your.email@example.com](mailto:your.email@example.com).

---

Made with ❤️ for the Vision Transformer community
