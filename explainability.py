"""
Explainability for the DenseNet121 chest X-ray classifier.

Two methods, both operating on a single preprocessed input tensor:

  generate_gradcam(model, input_tensor, target_layer=None, target_class=None)
      Grad-CAM heatmap overlaid on the original X-ray.
      Color scheme: RED = high relevance / likely-infected region, BLUE = low
      relevance (JET colormap), matching the paper.

  generate_lime(model, input_tensor, target_class=None)
      LIME superpixel explanation.
      Color scheme: GREEN = regions supporting the predicted class (infected),
      RED = regions arguing against it, matching the paper.

Both return uint8 RGB numpy arrays (H, W, 3), ready for st.image / PIL.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from config import (
    DEVICE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    denormalize,
    gradcam_target_layer,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _base_rgb_uint8(input_tensor: torch.Tensor) -> np.ndarray:
    """De-normalize the input tensor to a displayable (H, W, 3) uint8 RGB image."""
    img = denormalize(input_tensor.squeeze(0))  # (H, W, 3) float [0,1]
    return (img * 255).astype(np.uint8)


def _predicted_class(model: torch.nn.Module, input_tensor: torch.Tensor) -> int:
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor.to(DEVICE))
        return int(logits.argmax(dim=1).item())


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: Optional[torch.nn.Module] = None,
    target_class: Optional[int] = None,
    alpha: float = 0.45,
    return_cam: bool = False,
):
    """Return a Grad-CAM heatmap overlaid on the original X-ray (uint8 RGB).

    If ``return_cam`` is True, returns ``(overlay, cam)`` where ``cam`` is the
    normalized (IMG_SIZE, IMG_SIZE) float activation map.
    """
    model.eval()
    if target_layer is None:
        target_layer = gradcam_target_layer(model)

    input_tensor = input_tensor.to(DEVICE)

    activations: dict = {}
    gradients: dict = {}

    def fwd_hook(_module, _inp, out):
        activations["value"] = out.detach()

    def bwd_hook(_module, _grad_in, grad_out):
        gradients["value"] = grad_out[0].detach()

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        logits = model(input_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        model.zero_grad(set_to_none=True)
        score = logits[0, target_class]
        score.backward()

        acts = activations["value"][0]      # (C, h, w)
        grads = gradients["value"][0]        # (C, h, w)
    finally:
        h1.remove()
        h2.remove()

    # Channel weights = global-average-pooled gradients.
    weights = grads.mean(dim=(1, 2))                       # (C,)
    cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))  # (h, w)

    cam = cam.cpu().numpy().astype(np.float32)
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

    # JET: low -> blue, high -> red (matches the paper's relevance coloring).
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    base = _base_rgb_uint8(input_tensor)
    overlay = (alpha * heatmap + (1 - alpha) * base).astype(np.uint8)
    if return_cam:
        return overlay, cam
    return overlay


def describe_region(cam: np.ndarray, threshold: float = 0.6) -> str:
    """Turn a Grad-CAM map into a plain-language region description.

    Returns something like 'lower right lung region' based on where the
    high-activation mass concentrates in the image.
    """
    h, w = cam.shape
    ys, xs = np.where(cam >= threshold)
    if len(xs) == 0:  # fall back to the single hottest pixel
        idx = int(cam.argmax())
        ys, xs = np.array([idx // w]), np.array([idx % w])

    cy, cx = ys.mean() / h, xs.mean() / w
    vertical = "upper" if cy < 0.40 else ("lower" if cy > 0.60 else "central")
    # Radiological convention: the patient's right lung is on the image's left.
    horizontal = "right" if cx < 0.40 else ("left" if cx > 0.60 else "central")

    if vertical == "central" and horizontal == "central":
        return "central lung region"
    if horizontal == "central":
        return f"{vertical} central lung region"
    if vertical == "central":
        return f"mid {horizontal} lung region"
    return f"{vertical} {horizontal} lung region"


# --------------------------------------------------------------------------- #
# LIME
# --------------------------------------------------------------------------- #
def generate_lime(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    num_samples: int = 800,
    num_features: int = 8,
    batch_size: int = 32,
) -> np.ndarray:
    """Return a LIME explanation overlay (uint8 RGB).

    GREEN superpixels support the predicted class, RED argue against it.
    """
    from lime import lime_image
    from skimage.segmentation import mark_boundaries

    model.eval()
    if target_class is None:
        target_class = _predicted_class(model, input_tensor)

    base = _base_rgb_uint8(input_tensor)               # (H, W, 3) uint8
    base_float = base.astype(np.float64) / 255.0       # LIME prefers [0,1] doubles

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)

    def predict_fn(images: np.ndarray) -> np.ndarray:
        """images: (N, H, W, 3) float [0,1] -> class probabilities (N, num_classes)."""
        probs = []
        for i in range(0, len(images), batch_size):
            chunk = images[i : i + batch_size].astype(np.float32)
            chunk = (chunk - mean) / std                 # ImageNet normalize
            tensor = torch.from_numpy(chunk).permute(0, 3, 1, 2).to(DEVICE)
            with torch.no_grad():
                out = F.softmax(model(tensor), dim=1)
            probs.append(out.cpu().numpy())
        return np.concatenate(probs, axis=0)

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        base_float,
        predict_fn,
        labels=(target_class,),
        top_labels=None,
        hide_color=0,
        num_samples=num_samples,
        random_seed=42,
    )

    # mask: +1 where a superpixel supports the class, -1 where it argues against.
    _, mask = explanation.get_image_and_mask(
        label=target_class,
        positive_only=False,
        negative_only=False,
        num_features=num_features,
        hide_rest=False,
    )

    # Build a green/red translucent overlay on the original image.
    overlay = base.astype(np.float32).copy()
    green = np.array([0, 200, 0], dtype=np.float32)
    red = np.array([220, 0, 0], dtype=np.float32)
    beta = 0.45
    overlay[mask > 0] = (1 - beta) * overlay[mask > 0] + beta * green
    overlay[mask < 0] = (1 - beta) * overlay[mask < 0] + beta * red
    overlay = overlay.astype(np.uint8)

    # Draw superpixel boundaries for readability.
    bounded = mark_boundaries(overlay / 255.0, mask, color=(1, 1, 1), mode="thick")
    return (bounded * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Quick self-test (random weights, random input) — verifies shapes/plumbing.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from config import build_model

    print("[explain] Self-test with random model + input ...")
    m = build_model(pretrained=False).to(DEVICE)
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

    cam = generate_gradcam(m, x)
    print(f"[explain] Grad-CAM overlay: shape={cam.shape}, dtype={cam.dtype}")

    lime_img = generate_lime(m, x, num_samples=120)
    print(f"[explain] LIME overlay:     shape={lime_img.shape}, dtype={lime_img.dtype}")
    print("[explain] OK")
