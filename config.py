"""
Shared configuration and helpers for the XAI chest X-ray project.

Everything that must stay consistent across training, evaluation,
explainability and the Streamlit app lives here:
  - class names / ordering
  - image size and preprocessing (ImageNet normalization)
  - device selection (CUDA > Apple MPS > CPU)
  - model construction / loading (DenseNet121)

Framework: PyTorch + torchvision (chosen because torch + torchvision are
installed and Apple-Silicon MPS GPU is available on this machine).
"""

from __future__ import annotations

import os
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import DenseNet121_Weights

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

MODEL_PATH = os.path.join(MODELS_DIR, "densenet_gradcam.pt")

for _d in (MODELS_DIR, OUTPUTS_DIR, DATA_DIR):
    os.makedirs(_d, exist_ok=True)

# --------------------------------------------------------------------------- #
# Classes & image settings
# --------------------------------------------------------------------------- #
# On-disk folder layout. torchvision.datasets.ImageFolder sorts these
# alphabetically, so COVID19->0, NORMAL->1, PNEUMONIA->2 are the *raw* indices.
RAW_FOLDER_CLASSES: List[str] = ["COVID19", "NORMAL", "PNEUMONIA"]

# We train a BINARY model: NORMAL vs ABNORMAL (COVID + Pneumonia merged).
# The 3-way COVID-vs-pneumonia split is unreliable on out-of-distribution
# images (both present as bilateral airspace opacity), so normal-vs-abnormal
# screening is far more robust. CLASS_NAMES below are the *model* outputs.
CLASS_NAMES: List[str] = ["NORMAL", "ABNORMAL"]
NUM_CLASSES = len(CLASS_NAMES)

_NORMAL_RAW_IDX = RAW_FOLDER_CLASSES.index("NORMAL")  # == 1


def remap_to_binary(folder_idx: int) -> int:
    """Map an ImageFolder index (COVID19/NORMAL/PNEUMONIA) to a binary label.

    NORMAL -> 0 (CLASS_NAMES[0]); COVID19 & PNEUMONIA -> 1 (ABNORMAL).
    Pass this as ``target_transform`` to datasets.ImageFolder so train/eval/app
    all share the exact same label semantics.
    """
    return 0 if folder_idx == _NORMAL_RAW_IDX else 1

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def get_device() -> torch.device:
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
# X-rays are grayscale; we convert to 3 channels and apply ImageNet stats so the
# pretrained DenseNet sees inputs in the distribution it expects.
def build_train_transforms() -> transforms.Compose:
    """Augmentation kept mild so medical features are not distorted unrealistically."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=7),
            transforms.RandomAffine(degrees=0, scale=(0.92, 1.08)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_eval_transforms() -> transforms.Compose:
    """Deterministic transform used for validation, test and inference."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def preprocess_pil(img) -> torch.Tensor:
    """PIL image -> normalized (1, 3, H, W) tensor on DEVICE (for single-image inference)."""
    tensor = build_eval_transforms()(img.convert("RGB"))
    return tensor.unsqueeze(0)


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """(3, H, W) normalized tensor -> (H, W, 3) uint8-friendly float array in [0, 1]."""
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    arr = tensor.detach().cpu().numpy() * std + mean
    arr = np.clip(arr, 0.0, 1.0)
    return np.transpose(arr, (1, 2, 0))


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(pretrained: bool = True) -> nn.Module:
    """DenseNet121 with the classifier replaced for NUM_CLASSES.

    torchvision's DenseNet already applies global average pooling before the
    classifier, so we only swap in dropout + a new linear head.
    """
    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features  # 1024
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, NUM_CLASSES),
    )
    return model


def load_trained_model(model_path: str = MODEL_PATH, map_location=None) -> nn.Module:
    """Build the architecture and load trained weights for inference."""
    if map_location is None:
        map_location = DEVICE
    model = build_model(pretrained=False)
    state = torch.load(model_path, map_location=map_location)
    # Support both raw state_dict and checkpoint dicts.
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(map_location)
    model.eval()
    return model


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Last convolutional feature block of DenseNet121 (used as Grad-CAM target).

    We hook ``denseblock4`` (the final dense block, 1024 channels at 7x7) rather
    than ``norm5``: DenseNet's forward applies an in-place ``relu_`` to the
    post-norm5 features, which breaks a full-backward-hook on norm5. denseblock4's
    output is consumed by norm5 (not modified in place), so the hook is safe.
    """
    return model.features.denseblock4
