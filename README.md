<p align="center">
  <img src="images/banner.png" alt="Fruit Classification using CNN" width="100%">
</p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python">
<img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch">
<img src="https://img.shields.io/badge/Scikit--Learn-Latest-F7931E?style=for-the-badge&logo=scikitlearn">
<img src="https://img.shields.io/badge/Test%20Accuracy-77%25-brightgreen?style=for-the-badge">
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge">
<img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge">
</p>

# 🍎 Fruit Classification using Convolutional Neural Networks

A custom CNN, built from scratch in **PyTorch**, that classifies fruit images into five categories: **Apple, Banana, Grape, Mango and Strawberry**. The model reaches **77% test accuracy** on a held-out test set.

Fruit classification has practical uses in agriculture, the food industry and automated sorting systems. This project covers the full workflow: data loading and augmentation, model design, training with a learning-rate scheduler, and a class-by-class evaluation.

---

## 📑 Table of Contents
- [Dataset](#-dataset)
- [Model Architecture](#️-model-architecture)
- [Training Configuration](#️-training-configuration)
- [Results](#-results)
- [Key Insights](#-key-insights)
- [Limitations](#️-limitations)
- [Future Work](#-future-work)
- [How to Run](#️-how-to-run)
- [Project Structure](#-project-structure)
- [Author](#-author)

---

## 📂 Dataset

- **Source:** [Fruits Classification (Kaggle, by utkarshsaxenadn)](https://www.kaggle.com/datasets/utkarshsaxenadn/fruits-classification)
- **Classes (5):** Apple, Banana, Grape, Mango, Strawberry
- **Split:** pre-defined `train` / `valid` / `test` folders (about 9,700 training images, 200 validation images, 100 test images with 20 per class)
- **Input size:** 224 × 224 RGB

The dataset is **not included** in this repository. The notebook downloads it automatically using `kagglehub`.

### Preprocessing and augmentation

| Stage | Transforms |
|---|---|
| **Training** | Resize (224×224), Random Horizontal Flip (p = 0.5), Random Rotation (±15°), Color Jitter (brightness 0.2, contrast 0.2, saturation 0.2, hue 0.1), Normalize (ImageNet mean/std) |
| **Validation / Test** | Resize (224×224), Normalize (ImageNet mean/std) |

---

## 🏗️ Model Architecture

The network has **4 convolutional blocks**. Each block contains two 3×3 convolutions, each followed by Batch Normalization and ReLU, then 2×2 Max Pooling and Dropout (0.25). A Global Average Pooling layer feeds a small fully connected classifier head.

```
Input (3 × 224 × 224)
 ├─ Block 1: [Conv 32 → BN → ReLU] ×2 → MaxPool → Dropout(0.25)    → 32 × 112 × 112
 ├─ Block 2: [Conv 64 → BN → ReLU] ×2 → MaxPool → Dropout(0.25)    → 64 × 56 × 56
 ├─ Block 3: [Conv 128 → BN → ReLU] ×2 → MaxPool → Dropout(0.25)   → 128 × 28 × 28
 ├─ Block 4: [Conv 256 → BN → ReLU] ×2 → MaxPool → Dropout(0.25)   → 256 × 14 × 14
 ├─ Global Average Pooling → Flatten                                → 256
 ├─ Linear 256 → 512 → BN → ReLU → Dropout(0.5)
 ├─ Linear 512 → 256 → BN → ReLU → Dropout(0.5)
 └─ Linear 256 → 5 (class logits)
```

- **Total parameters:** 1,439,909 (all trainable)
- Global Average Pooling keeps the model small: the classifier head sees 256 features instead of a flattened 14×14×256 map.

---

## ⚙️ Training Configuration

| Setting | Value |
|---|---|
| Optimizer | Adam (lr = 0.001, weight decay = 1e-4) |
| Loss function | Cross-Entropy Loss |
| LR scheduler | ReduceLROnPlateau (factor 0.5, patience 5) |
| Batch size | 32 |
| Max epochs | 50 |
| Early stopping | Patience of 10 epochs on validation accuracy |
| Hardware | CUDA GPU |
| Checkpointing | Best model (highest validation accuracy) is saved and used for testing |

Training was run for **21 epochs** and the best validation accuracy was reached at epoch 20. The learning rate stayed at `0.001` throughout, so the scheduler never needed to reduce it.

---

## 📊 Results

| Metric | Value |
|---|---|
| Best Validation Accuracy | **78.00%** |
| Test Accuracy | **77.00%** |
| Test Loss | 0.6555 |
| Total Parameters | 1,439,909 |

### Per-class performance (test set, 20 images per class)

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| 🍎 Apple | 0.71 | 0.50 | 0.59 |
| 🍌 Banana | 0.84 | 0.80 | 0.82 |
| 🍇 Grape | 0.89 | 0.80 | 0.84 |
| 🥭 Mango | 0.64 | 0.90 | 0.75 |
| 🍓 Strawberry | 0.81 | 0.85 | 0.83 |
| **Macro average** | **0.78** | **0.77** | **0.77** |

### Confusion matrix

<p align="center">
  <img src="images/confusion_matrix.png" alt="Confusion Matrix" width="55%">
</p>

### Training curves

<p align="center">
  <img src="images/training_curves.png" alt="Training and validation curves" width="85%">
</p>

### Sample predictions

The figure shows the first 8 images of the test set (all from the Apple class). Green titles mark correct predictions and red titles mark mistakes.

<p align="center">
  <img src="images/sample_predictions.png" alt="Sample predictions" width="95%">
</p>

---

## 🔍 Key Insights

- **Grape** has the highest precision (0.89), and **Banana** and **Strawberry** also perform well (F1 above 0.80).
- **Apple** is the hardest class (recall 0.50). Out of 20 Apple images, 6 were predicted as Mango and 3 as Strawberry.
- **Mango** has high recall (0.90) but the lowest precision (0.64). The model tends to predict Mango for other fruits, absorbing 6 Apple and 4 Banana images.
- Training and validation curves move down together, and validation and test accuracy are close, so there is no sign of heavy overfitting.
- Validation accuracy is noisy from epoch to epoch because the validation set is small (200 images).

---

## ⚠️ Limitations

- The validation set (200 images) and test set (100 images) are small, so a single image changes accuracy by 0.5–1%. Treat the results as indicative, not exact.
- Many dataset images are illustrations, cut fruit or food photos (for example an apple pie), which the model finds hard.
- The model is trained from scratch on about 9,700 images without pretrained weights.

---

## 🚀 Future Work

- **Transfer learning** with pretrained models (ResNet, EfficientNet, MobileNet), which should improve accuracy considerably
- Cleaner and larger dataset, with more varied backgrounds and lighting
- Hyperparameter tuning (learning rate, dropout, augmentation strength)
- Cross-validation for a more reliable accuracy estimate
- Deploy as a web app (Streamlit or Flask) for real-time predictions

---

## ▶️ How to Run

The notebook was developed on Google Colab with a GPU, and downloads the dataset using `kagglehub`.

```bash
git clone https://github.com/<your-username>/Fruit-Classification-CNN.git
cd Fruit-Classification-CNN
pip install -r requirements.txt
jupyter notebook Fruit_CNN.ipynb
```

**Note:** the dataset paths in the notebook point to the default `kagglehub` cache location (`/root/.cache/kagglehub/...`), which is the Colab layout. If you run it locally, print the `path` returned by `kagglehub.dataset_download(...)` in the first cell and update `train_path`, `valid_path` and `test_path` accordingly. A CUDA GPU is recommended; the code falls back to CPU automatically.

---

## 📁 Project Structure

```
Fruit-Classification-CNN/
├── README.md
├── Fruit_CNN.ipynb          # full code: data, model, training, evaluation
├── requirements.txt
├── LICENSE
├── docs/
│   ├── CNN_project.pptx     # presentation slides
│   └── CNN_Report.pdf       # project report
└── images/
    ├── banner.png
    ├── confusion_matrix.png
    ├── training_curves.png
    └── sample_predictions.png
```

---

## 👤 Author

**Arghya Daw**
B.Tech, Computer Science Engineering, University of Kalyani

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/(https://www.linkedin.com/in/arghya-daw-a88249312/))
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat-square&logo=github)](https://github.com/[your-github-username](https://github.com/ArghyaDaw)

---

<p align="center">If you found this project useful, consider giving it a ⭐</p>
