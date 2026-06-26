"""
Streamlit app for explainable chest X-ray classification.

Tabs:
  1. Diagnose    — upload an X-ray, get prediction + Grad-CAM + LIME explanations.
  2. Performance — training curves, confusion matrix, metrics, dataset distribution.
  3. About       — plain-language description of the project.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from config import (
    CLASS_NAMES,
    DEVICE,
    MODEL_PATH,
    OUTPUTS_DIR,
    load_trained_model,
    preprocess_pil,
)
from explainability import describe_region, generate_gradcam, generate_lime

st.set_page_config(page_title="XAI Chest X-ray", page_icon="🫁", layout="wide")

# Friendly labels for display.
PRETTY = {
    "COVID19": "COVID-19",
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "ABNORMAL": "Abnormal (COVID / Pneumonia)",
}


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return load_trained_model()


def _load_json(name: str):
    path = os.path.join(OUTPUTS_DIR, name)
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return None


def _output_img(name: str):
    path = os.path.join(OUTPUTS_DIR, name)
    return path if os.path.exists(path) else None


# --------------------------------------------------------------------------- #
# Tab 1 — Diagnose
# --------------------------------------------------------------------------- #
def tab_diagnose():
    st.header("Diagnose a Chest X-ray")
    st.caption(
        "Upload a chest X-ray image. The model predicts COVID-19, Normal, or "
        "Pneumonia and explains *why* using Grad-CAM and LIME."
    )

    model = get_model()
    if model is None:
        st.warning(
            f"No trained model found at `{MODEL_PATH}`. "
            "Run `python train.py` first to enable predictions."
        )
        return

    uploaded = st.file_uploader(
        "Chest X-ray image", type=["png", "jpg", "jpeg"], accept_multiple_files=False
    )
    if uploaded is None:
        st.info("Awaiting an image upload.")
        return

    pil_img = Image.open(uploaded).convert("RGB")
    input_tensor = preprocess_pil(pil_img).to(DEVICE)

    # ---- Prediction ---- #
    with torch.no_grad():
        probs = F.softmax(model(input_tensor), dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    col_img, col_pred = st.columns([1, 1])
    with col_img:
        st.subheader("Uploaded image")
        st.image(pil_img, use_column_width=True)
    with col_pred:
        st.subheader("Prediction")
        st.markdown(f"### {PRETTY[pred_class]}  ·  {confidence * 100:.1f}%")
        prob_df = pd.DataFrame(
            {"class": [PRETTY[c] for c in CLASS_NAMES], "confidence": probs}
        ).set_index("class")
        st.bar_chart(prob_df, height=240)

    # ---- Explanations ---- #
    st.divider()
    st.subheader("Why did the model decide this?")
    with st.spinner("Generating Grad-CAM and LIME explanations..."):
        gradcam_overlay, cam = generate_gradcam(
            model, input_tensor, target_class=pred_idx, return_cam=True
        )
        lime_overlay = generate_lime(model, input_tensor, target_class=pred_idx)

    c1, c2 = st.columns(2)
    with c1:
        st.image(gradcam_overlay, caption="Grad-CAM heatmap", use_column_width=True)
        st.markdown(
            "**Legend** — "
            "<span style='color:#d62728'>**red = high relevance / likely-infected**</span> · "
            "<span style='color:#1f77b4'>**blue = low relevance**</span>",
            unsafe_allow_html=True,
        )
    with c2:
        st.image(lime_overlay, caption="LIME explanation", use_column_width=True)
        st.markdown(
            "**Legend** — "
            "<span style='color:#2ca02c'>**green = supports prediction (infected)**</span> · "
            "<span style='color:#d62728'>**red = argues against**</span>",
            unsafe_allow_html=True,
        )

    # ---- Auto-generated explanation text ---- #
    region = describe_region(cam)
    st.info(
        f"The model predicts **{PRETTY[pred_class]}** with **{confidence * 100:.0f}%** "
        f"confidence. The Grad-CAM heatmap highlights the **{region}** as most "
        f"influential to this decision, and the LIME segmentation marks the "
        f"corresponding superpixels (in green) as the regions most supporting the "
        f"prediction."
    )

    st.caption(
        "⚠️ Research/educational demo only — not a medical device and not a "
        "substitute for professional diagnosis."
    )


# --------------------------------------------------------------------------- #
# Tab 2 — Performance dashboard
# --------------------------------------------------------------------------- #
def tab_performance():
    st.header("Model Performance Dashboard")

    metrics = _load_json("evaluation_metrics.json")
    summary = _load_json("dataset_summary.json")

    # ---- Headline metric ---- #
    if metrics:
        cols = st.columns(3)
        cols[0].metric("Overall accuracy", f"{metrics['overall_accuracy'] * 100:.1f}%")
        cols[1].metric("Macro F1", f"{metrics.get('macro_f1', 0) * 100:.1f}%")
        cols[2].metric("Weighted F1", f"{metrics.get('weighted_f1', 0) * 100:.1f}%")
    else:
        st.warning("No `evaluation_metrics.json` yet. Run `python evaluate.py`.")

    # ---- Training curves ---- #
    st.subheader("Training curves")
    acc_p, loss_p = _output_img("accuracy_plot.png"), _output_img("loss_plot.png")
    if acc_p or loss_p:
        c1, c2 = st.columns(2)
        if acc_p:
            c1.image(acc_p, caption="Accuracy", use_column_width=True)
        if loss_p:
            c2.image(loss_p, caption="Loss", use_column_width=True)
    else:
        st.info("No training plots yet. Run `python train.py`.")

    # ---- Confusion matrix + per-class table ---- #
    st.subheader("Test-set performance")
    cm_p = _output_img("confusion_matrix.png")
    c1, c2 = st.columns([1, 1])
    with c1:
        if cm_p:
            st.image(cm_p, caption="Confusion matrix", use_column_width=True)
        else:
            st.info("No confusion matrix yet. Run `python evaluate.py`.")
    with c2:
        if metrics:
            rows = []
            for cls, m in metrics["per_class"].items():
                rows.append({
                    "Class": PRETTY.get(cls, cls),
                    "Precision": f"{m['precision']:.3f}",
                    "Recall": f"{m['recall']:.3f}",
                    "F1": f"{m['f1']:.3f}",
                    "Support": m["support"],
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # ---- Dataset distribution ---- #
    st.subheader("Dataset class distribution")
    if summary:
        dist = pd.DataFrame({
            "Train": [summary["train"][c] for c in CLASS_NAMES],
            "Test": [summary["test"][c] for c in CLASS_NAMES],
        }, index=[PRETTY[c] for c in CLASS_NAMES])
        st.bar_chart(dist, height=300)
        st.caption(f"Total images: {summary.get('total_images', 'n/a')}")
    else:
        st.info("No `dataset_summary.json` yet. Run `python data_summary.py`.")


# --------------------------------------------------------------------------- #
# Tab 3 — About
# --------------------------------------------------------------------------- #
def tab_about():
    st.header("About this project")
    st.markdown(
        """
This tool demonstrates **explainable AI (XAI)** for chest X-ray screening. It
classifies an X-ray into one of three categories — **COVID-19**, **Normal**, or
**Pneumonia** — and, crucially, shows *which parts of the image* drove the
decision, so a human can sanity-check the model's reasoning.

### The data
It is trained on the public Kaggle dataset
**"Chest X-ray (COVID-19 & Pneumonia)" by Prashant Patel**, which provides
labelled chest X-rays already split into training and test sets across the three
classes.

### The model
The classifier is a **DenseNet121** convolutional neural network, pretrained on
millions of natural images (ImageNet) and then adapted to chest X-rays. Training
happens in two stages: first the new classification layer is trained while the
pretrained "vision" stays fixed, then the deeper layers are gently fine-tuned on
X-rays. This transfer-learning approach works well even with limited medical data.

### The explanations
A prediction alone is not enough in medicine — you need to know *why*. Two
complementary methods are used:

- **Grad-CAM** produces a heatmap over the X-ray. **Red** regions had the
  greatest influence on the prediction (typically the suspected infected area);
  **blue** regions had little influence.
- **LIME** breaks the image into small segments and tests which ones actually
  support the model's answer. Segments shown in **green** support the predicted
  class; segments in **red** argue against it.

When both methods point at the same lung region, you can be more confident the
model is "looking" at clinically meaningful areas rather than artifacts.

### Important
This is an **academic / research demonstration**. It is **not** a medical device
and must **not** be used for real diagnosis or treatment decisions. Always
consult a qualified radiologist or physician.
        """
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    st.title("🫁 Explainable AI for Chest X-ray Classification")
    st.caption(f"DenseNet121 · Grad-CAM + LIME · running on `{DEVICE}`")

    t1, t2, t3 = st.tabs(["🔬 Diagnose", "📊 Model Performance", "ℹ️ About"])
    with t1:
        tab_diagnose()
    with t2:
        tab_performance()
    with t3:
        tab_about()


if __name__ == "__main__":
    main()
