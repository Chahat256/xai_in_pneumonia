# Explainable AI for Chest X-ray Classification (COVID-19 / Normal / Pneumonia)

Classify chest X-rays into **COVID-19**, **Normal**, or **Pneumonia** with a
**DenseNet121** model, and explain every prediction visually using **Grad-CAM**
and **LIME**. Includes a multi-tab **Streamlit** app for interactive diagnosis
and a model-performance dashboard.

> ⚠️ **Academic / research demonstration only.** This is **not** a medical
> device and must **not** be used for real diagnosis or treatment decisions.
> Always consult a qualified radiologist or physician.

---

## Features

- **DenseNet121** (ImageNet-pretrained) with a custom 3-class head.
- **Two-phase training**: train the head with the backbone frozen, then
  fine-tune the last DenseNet blocks at a low learning rate.
- Mild, medically-safe augmentation (horizontal flip, small rotation, slight zoom).
- **Class weighting** to handle dataset imbalance.
- **Grad-CAM** heatmaps (red = high relevance / likely-infected, blue = low).
- **LIME** superpixel explanations (green = supports prediction, red = against).
- **Streamlit app** with three tabs: Diagnose, Model Performance, About.
- Runs on **GPU automatically** (CUDA → Apple MPS → CPU).

## Tech stack

PyTorch + torchvision, scikit-learn, OpenCV, LIME, Matplotlib, Streamlit.

---

## Project structure

```
xai_in_pneumonia/
├── config.py            # shared: paths, classes, transforms, device, model build/load
├── download_dataset.py  # download + unzip the Kaggle dataset into data/
├── data_summary.py      # count images per class/split -> outputs/dataset_summary.json
├── train.py             # two-phase DenseNet121 training
├── evaluate.py          # test-set metrics + confusion matrix
├── explainability.py    # generate_gradcam() and generate_lime()
├── app.py               # Streamlit web app (3 tabs)
├── requirements.txt
├── README.md
├── models/              # trained weights (densenet_gradcam.pt) — gitignored
├── outputs/             # plots, metrics, summaries (JSON/PNG)
└── data/                # train/ and test/ (gitignored)
```

---

## Setup

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

### 2. Configure the Kaggle API (for dataset download)

1. Create a Kaggle account, then go to **https://www.kaggle.com/settings** →
   **API** → **Create New Token**. This downloads `kaggle.json`.
2. Place it where the Kaggle client expects it:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```
   If credentials are missing, `download_dataset.py` prints these instructions.

Dataset:
[Chest X-ray (COVID-19 & Pneumonia) — Prashant Patel](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia).

---

## Usage — run in this order

```bash
python download_dataset.py     # download + unzip dataset into data/{train,test}
python data_summary.py         # write outputs/dataset_summary.json
python train.py                # train (saves models/densenet_gradcam.pt + plots)
python evaluate.py             # write metrics + confusion matrix
streamlit run app.py           # launch the interactive app
```

### Useful training flags

```bash
python train.py \
  --head-epochs 5 --finetune-epochs 18 \
  --head-lr 1e-3 --finetune-lr 1e-5 \
  --unfreeze-blocks 2 --batch-size 32
```

Run `python train.py --help` for all options.

---

## Outputs

| File | Produced by | Used by |
|------|-------------|---------|
| `outputs/dataset_summary.json` | `data_summary.py` | dashboard |
| `models/densenet_gradcam.pt` | `train.py` | evaluate, app |
| `outputs/training_history.json` | `train.py` | — |
| `outputs/accuracy_plot.png`, `loss_plot.png` | `train.py` | dashboard |
| `outputs/evaluation_metrics.json` | `evaluate.py` | dashboard |
| `outputs/confusion_matrix.png` | `evaluate.py` | dashboard |

---

## Expected runtimes (rough)

- **Dataset download**: a few minutes (a few hundred MB).
- **Training**: ~20–40 min on a modern GPU (CUDA / Apple MPS) for the default
  ~20 epochs; substantially longer on CPU. Reduce `--finetune-epochs` to iterate
  faster.
- **Evaluation**: under a minute.
- **Per-image explanation** in the app: a few seconds (LIME runs many forward
  passes).

---

## The explainability methods

- **Grad-CAM** highlights the image regions most responsible for the predicted
  class as a heatmap (**red** = high influence, **blue** = low). Target layer:
  DenseNet121's final dense block.
- **LIME** segments the X-ray into superpixels and identifies which segments
  support the prediction (**green**) versus argue against it (**red**).

When both methods agree on a lung region, confidence that the model is attending
to clinically meaningful areas increases.

---

## Disclaimer

For academic and research purposes only. Not a substitute for professional
medical diagnosis.
