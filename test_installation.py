"""
Quick installation test script.

Run this to verify that VIT-Visualizer is installed correctly
and all dependencies are available.
"""

import sys
import importlib

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")

    required_packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('transformers', 'Transformers'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('PIL', 'Pillow'),
        ('sklearn', 'scikit-learn'),
        ('cv2', 'OpenCV'),
        ('gradio', 'Gradio'),
        ('einops', 'einops'),
    ]

    failed = []
    for package, name in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {name}")
        except ImportError as e:
            print(f"✗ {name} - {e}")
            failed.append(name)

    if failed:
        print(f"\n⚠️  Missing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All required packages are installed!")
        return True


def test_vit_visualizer():
    """Test that VIT-Visualizer modules can be imported."""
    print("\nTesting VIT-Visualizer modules...")

    try:
        from vit_visualizer.models.dinov2 import DINOv2Model
        print("✓ DINOv2Model")
    except ImportError as e:
        print(f"✗ DINOv2Model - {e}")
        return False

    try:
        from vit_visualizer.models.clip import CLIPModel
        print("✓ CLIPModel")
    except ImportError as e:
        print(f"✗ CLIPModel - {e}")
        return False

    try:
        from vit_visualizer.visualizations.attention import (
            visualize_attention_map,
            visualize_attention_rollout
        )
        print("✓ Attention visualizations")
    except ImportError as e:
        print(f"✗ Attention visualizations - {e}")
        return False

    try:
        from vit_visualizer.visualizations.features import (
            visualize_patch_embeddings,
            visualize_patch_similarity
        )
        print("✓ Feature visualizations")
    except ImportError as e:
        print(f"✗ Feature visualizations - {e}")
        return False

    try:
        from vit_visualizer.utils.image_processing import (
            load_image,
            preprocess_image
        )
        print("✓ Image processing utilities")
    except ImportError as e:
        print(f"✗ Image processing utilities - {e}")
        return False

    print("\n✓ All VIT-Visualizer modules loaded successfully!")
    return True


def test_basic_functionality():
    """Test basic functionality without downloading models."""
    print("\nTesting basic functionality...")

    try:
        import torch
        import numpy as np
        from PIL import Image
        from vit_visualizer.visualizations.attention import visualize_attention_map
        from vit_visualizer.utils.image_processing import preprocess_image

        # Create dummy data
        print("Creating dummy data...")
        dummy_img = Image.fromarray(
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        )

        # Test preprocessing
        print("Testing image preprocessing...")
        img_tensor = preprocess_image(dummy_img, size=224)
        assert img_tensor.shape == (3, 224, 224), "Incorrect tensor shape"
        print("✓ Image preprocessing works")

        # Test attention visualization
        print("Testing attention visualization...")
        dummy_attention = torch.rand(14, 14)
        vis = visualize_attention_map(dummy_attention, img_tensor.unsqueeze(0))
        assert isinstance(vis, Image.Image), "Visualization should return PIL Image"
        print("✓ Attention visualization works")

        print("\n✓ Basic functionality test passed!")
        return True

    except Exception as e:
        print(f"\n✗ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_cuda():
    """Check if CUDA is available."""
    print("\nChecking CUDA availability...")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA is available")
            print(f"  Device: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
        else:
            print("ℹ️  CUDA is not available (CPU only)")
            print("  Models will run on CPU (slower)")
    except Exception as e:
        print(f"⚠️  Could not check CUDA: {e}")


def main():
    """Run all tests."""
    print("=" * 60)
    print("VIT-Visualizer Installation Test")
    print("=" * 60)

    results = []

    # Test imports
    results.append(("Package imports", test_imports()))

    # Test VIT-Visualizer modules
    results.append(("VIT-Visualizer modules", test_vit_visualizer()))

    # Test basic functionality
    results.append(("Basic functionality", test_basic_functionality()))

    # Check CUDA
    check_cuda()

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{name}: {status}")
        all_passed = all_passed and passed

    print("=" * 60)

    if all_passed:
        print("\n🎉 All tests passed! VIT-Visualizer is ready to use.")
        print("\nNext steps:")
        print("1. Run the demo: python demo/app.py")
        print("2. Try the examples in the examples/ directory")
        print("3. Check the README.md for more information")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        print("Try: pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())
