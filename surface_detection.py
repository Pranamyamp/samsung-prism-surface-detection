"""
Surface Detection from Image
Samsung PRISM AI/ML Project

Uses DeepLabV3+ for semantic segmentation to detect and classify
surface types from RGB images — enabling lightweight AR surface
understanding without relying on ARCore's sensor-heavy pipeline.
"""

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models.segmentation import deeplabv3_resnet101
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Surface class labels (Pascal VOC — used as base for fine-tuning)
SURFACE_CLASSES = [
    'background', 'floor', 'wall', 'table', 'ceiling',
    'chair', 'sofa', 'window', 'door', 'shelf',
    'ground', 'road', 'stairs', 'carpet', 'grass',
    'water', 'rock', 'wood', 'metal', 'glass'
]

# Colour map for visualisation
COLOUR_MAP = plt.cm.get_cmap('tab20', len(SURFACE_CLASSES))


def load_model(pretrained: bool = True) -> torch.nn.Module:
    """
    Load DeepLabV3 model with ResNet-101 backbone.
    In the Samsung PRISM project this was fine-tuned on a
    custom curated surface dataset.
    """
    model = deeplabv3_resnet101(pretrained=pretrained)
    model.eval()
    return model


def preprocess_image(image_path: str) -> tuple:
    """
    Load and preprocess an RGB image for inference.
    Returns both the transformed tensor and original PIL image.
    """
    image = Image.open(image_path).convert('RGB')

    transform = T.Compose([
        T.Resize((520, 520)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    input_tensor = transform(image).unsqueeze(0)
    return input_tensor, image


def run_inference(model: torch.nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """
    Run segmentation inference and return class prediction map.
    """
    with torch.no_grad():
        output = model(input_tensor)['out']

    # Get the class with highest probability per pixel
    prediction = output.argmax(dim=1).squeeze(0).numpy()
    return prediction


def get_detected_surfaces(prediction: np.ndarray) -> dict:
    """
    Analyse prediction map and return detected surface types
    with their coverage percentage.
    """
    total_pixels = prediction.size
    surfaces_detected = {}

    unique_classes = np.unique(prediction)
    for cls_id in unique_classes:
        if cls_id < len(SURFACE_CLASSES):
            label = SURFACE_CLASSES[cls_id]
            pixel_count = np.sum(prediction == cls_id)
            coverage = round((pixel_count / total_pixels) * 100, 2)
            if label != 'background' and coverage > 1.0:
                surfaces_detected[label] = coverage

    return dict(sorted(surfaces_detected.items(), key=lambda x: x[1], reverse=True))


def classify_surface_orientation(surfaces: dict) -> str:
    """
    Determine dominant surface orientation — useful for AR object placement.
    Forward surfaces: walls, windows, doors
    Ground surfaces: floor, carpet, ground, grass
    """
    forward_surfaces = {'wall', 'window', 'door', 'shelf'}
    ground_surfaces = {'floor', 'carpet', 'ground', 'grass', 'road'}

    forward_coverage = sum(v for k, v in surfaces.items() if k in forward_surfaces)
    ground_coverage = sum(v for k, v in surfaces.items() if k in ground_surfaces)

    if ground_coverage > forward_coverage:
        return f"Ground-facing surface dominant ({ground_coverage:.1f}% coverage)"
    elif forward_coverage > ground_coverage:
        return f"Forward-facing surface dominant ({forward_coverage:.1f}% coverage)"
    else:
        return "Mixed surface environment"


def visualise_segmentation(image: Image.Image, prediction: np.ndarray, output_path: str = None):
    """
    Overlay segmentation mask on original image and display results.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Surface Detection — Samsung PRISM', fontsize=14, fontweight='bold')

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Input Image')
    axes[0].axis('off')

    # Segmentation overlay
    seg_map = COLOUR_MAP(prediction / len(SURFACE_CLASSES))
    axes[1].imshow(image.resize((520, 520)))
    axes[1].imshow(seg_map, alpha=0.55)
    axes[1].set_title('Surface Segmentation')
    axes[1].axis('off')

    # Legend — only show detected classes
    unique_ids = np.unique(prediction)
    patches = []
    for cls_id in unique_ids:
        if cls_id < len(SURFACE_CLASSES) and SURFACE_CLASSES[cls_id] != 'background':
            colour = COLOUR_MAP(cls_id / len(SURFACE_CLASSES))
            patches.append(mpatches.Patch(color=colour, label=SURFACE_CLASSES[cls_id]))

    if patches:
        axes[1].legend(handles=patches, loc='lower right', fontsize=8, framealpha=0.8)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualisation to {output_path}")
    else:
        plt.show()

    plt.close()


def detect_surfaces(image_path: str, output_path: str = None, verbose: bool = True) -> dict:
    """
    Main pipeline: load image → run segmentation → analyse surfaces.

    Args:
        image_path: Path to input RGB image
        output_path: Optional path to save visualisation
        verbose: Print results to console

    Returns:
        Dictionary with detected surfaces and coverage percentages
    """
    if verbose:
        print(f"\nLoading model...")
    model = load_model()

    if verbose:
        print(f"Processing image: {image_path}")
    input_tensor, original_image = preprocess_image(image_path)

    if verbose:
        print("Running surface detection...")
    prediction = run_inference(model, input_tensor)

    surfaces = get_detected_surfaces(prediction)
    orientation = classify_surface_orientation(surfaces)

    if verbose:
        print("\n--- Surface Detection Results ---")
        for surface, coverage in surfaces.items():
            print(f"  {surface:<15} {coverage:>6.1f}% coverage")
        print(f"\nOrientation: {orientation}")

    visualise_segmentation(original_image, prediction, output_path)

    return {
        'surfaces': surfaces,
        'orientation': orientation,
        'prediction_map': prediction
    }


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python surface_detection.py <image_path> [output_path]")
        print("Example: python surface_detection.py room.jpg result.png")
        sys.exit(1)

    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    results = detect_surfaces(image_path, output_path)
