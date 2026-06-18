"""
Instance Segmentation for Surface Detection
Samsung PRISM AI/ML Project

Uses Mask R-CNN to detect individual surface instances within a scene,
complementing the DeepLabV3 semantic segmentation approach.
"""

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models.detection import maskrcnn_resnet50_fpn
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import random

# Surface-relevant COCO categories
SURFACE_RELEVANT_LABELS = {
    1: 'person', 57: 'chair', 58: 'couch', 59: 'potted plant',
    60: 'bed', 61: 'dining table', 62: 'toilet', 63: 'tv',
    67: 'laptop', 72: 'tv', 84: 'book', 86: 'clock'
}

CONFIDENCE_THRESHOLD = 0.75


def load_maskrcnn_model() -> torch.nn.Module:
    """
    Load pretrained Mask R-CNN model.
    In the Samsung PRISM project this was fine-tuned
    for surface-specific instance detection.
    """
    model = maskrcnn_resnet50_fpn(pretrained=True)
    model.eval()
    return model


def preprocess(image_path: str) -> tuple:
    """Load and convert image to tensor for Mask R-CNN."""
    image = Image.open(image_path).convert('RGB')
    transform = T.ToTensor()
    return transform(image), image


def run_maskrcnn(model: torch.nn.Module, tensor: torch.Tensor, threshold: float = CONFIDENCE_THRESHOLD) -> dict:
    """
    Run Mask R-CNN inference and filter by confidence threshold.
    Returns boxes, masks, labels and scores above threshold.
    """
    with torch.no_grad():
        predictions = model([tensor])[0]

    keep = predictions['scores'] > threshold
    return {
        'boxes': predictions['boxes'][keep].numpy(),
        'masks': predictions['masks'][keep].detach().numpy(),
        'labels': predictions['labels'][keep].numpy(),
        'scores': predictions['scores'][keep].numpy()
    }


def visualise_instances(image: Image.Image, predictions: dict, output_path: str = None):
    """
    Draw segmentation masks and bounding boxes on image.
    Each detected instance gets a unique colour.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Instance Segmentation — Samsung PRISM', fontsize=14, fontweight='bold')

    axes[0].imshow(image)
    axes[0].set_title('Input Image')
    axes[0].axis('off')

    overlay = np.array(image).copy()
    n_instances = len(predictions['boxes'])

    for i in range(n_instances):
        colour = [random.randint(100, 255) for _ in range(3)]
        mask = predictions['masks'][i, 0] > 0.5
        overlay[mask] = (
            overlay[mask] * 0.5 +
            np.array(colour) * 0.5
        ).astype(np.uint8)

    axes[1].imshow(overlay)

    for i in range(n_instances):
        box = predictions['boxes'][i]
        score = predictions['scores'][i]
        label_id = predictions['labels'][i]
        label = SURFACE_RELEVANT_LABELS.get(label_id, f'object_{label_id}')

        rect = plt.Rectangle(
            (box[0], box[1]), box[2] - box[0], box[3] - box[1],
            linewidth=1.5, edgecolor='white', facecolor='none'
        )
        axes[1].add_patch(rect)
        axes[1].text(
            box[0], box[1] - 4,
            f'{label} {score:.2f}',
            color='white', fontsize=8,
            bbox=dict(facecolor='black', alpha=0.5, pad=1)
        )

    axes[1].set_title(f'Detected Instances ({n_instances} found)')
    axes[1].axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()

    plt.close()


def detect_instances(image_path: str, output_path: str = None, verbose: bool = True) -> dict:
    """
    Run Mask R-CNN instance segmentation pipeline.

    Args:
        image_path: Path to input image
        output_path: Optional path to save result
        verbose: Print detections to console

    Returns:
        Dictionary of predictions
    """
    if verbose:
        print(f"\nLoading Mask R-CNN model...")
    model = load_maskrcnn_model()

    if verbose:
        print(f"Processing: {image_path}")
    tensor, image = preprocess(image_path)

    if verbose:
        print("Running instance segmentation...")
    predictions = run_maskrcnn(model, tensor)

    if verbose:
        print(f"\n--- Instance Detection Results ---")
        for i in range(len(predictions['boxes'])):
            label_id = predictions['labels'][i]
            label = SURFACE_RELEVANT_LABELS.get(label_id, f'object_{label_id}')
            print(f"  {label:<20} confidence: {predictions['scores'][i]:.2f}")

    visualise_instances(image, predictions, output_path)
    return predictions


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python instance_segmentation.py <image_path> [output_path]")
        sys.exit(1)

    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    detect_instances(image_path, output_path)
