# Iris Flower Classification Using KNN

**DecodeLabs AI Engineering Internship · Batch 2026 · Project 2**

---

## Overview

A complete Supervised Machine Learning pipeline that classifies Iris flower species using the K-Nearest Neighbors (KNN) algorithm. This project follows the full IPO (Input → Process → Output) framework — from raw data ingestion to validated intelligent predictions.

> "We do not write the rules. We provide history, and the machine derives the logic." — DecodeLabs

---

## Objectives

- Load and explore the Iris benchmark dataset (150 samples, 3 classes, 4 features)
- Preprocess data using StandardScaler (Mean = 0, Variance = 1)
- Split data into 80% training / 20% testing with shuffle
- Select optimal K using the Elbow Method
- Train and evaluate a KNeighborsClassifier
- Validate results with Confusion Matrix and weighted F1 Score

---

## Dataset

| Property | Details |
|:---|:---|
| Total Samples | 150 (perfectly balanced) |
| Classes | 3 — Setosa, Versicolor, Virginica |
| Features | 4 — Sepal Length, Sepal Width, Petal Length, Petal Width |
| Source | sklearn.datasets.load_iris |

---

## Pipeline Architecture

```
INPUT              PROCESS                  OUTPUT
─────              ───────                  ──────
Iris Dataset  →    StandardScaler      →    Confusion Matrix
4 Features    →    Train/Test Split    →    F1 Score
3 Classes     →    Elbow Method (K)   →    Accuracy
              →    KNN Algorithm       →    Predictions
```

---

## Concepts Applied

| Concept | Implementation | Why It Matters |
|:---|:---|:---|
| Data Loading | sklearn.datasets.load_iris | Standard benchmark dataset |
| Feature Scaling | StandardScaler | Removes distance bias in KNN |
| Train-Test Split | train_test_split(test_size=0.2) | Prevents data leakage |
| Optimal K | Elbow Method (K=1 to K=20) | Avoids overfitting / underfitting |
| Classification | KNeighborsClassifier | Proximity-based majority vote |
| Evaluation | Confusion Matrix + F1 Score | Beyond accuracy — true model quality |

---

## Results

| Metric | Score |
|:---|:---|
| Accuracy | 100% |
| F1 Score (weighted) | 1.0000 |
| Test samples classified correctly | 30 / 30 |

---

## Visualizations

The script auto-generates `iris_results.png` containing 3 charts:

| Chart | Description |
|:---|:---|
| Elbow Curve | Error rate vs K value — identifies the optimal K |
| Confusion Matrix | Heatmap of predicted vs actual species |
| Feature Scatter | Petal Length vs Petal Width showing class separation |

---

## Project Structure

```
DecodeLabs-Project2/
│
├── iris_classifier.py    ← Complete ML pipeline (load → scale → train → evaluate)
├── iris_results.png      ← Elbow curve + Confusion matrix + Scatter plot
└── README.md             ← Project documentation
```

---

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/arathy-2005/DecodeLabs-Project2.git
cd DecodeLabs-Project2

# 2. Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn

# 3. Run the classifier
python iris_classifier.py
```

Expected output:
```
=======================================================
  DecodeLabs Project 2 — Iris Data Classification
=======================================================
Dataset Overview    → 150 samples, 4 features, 3 classes
Train-Test Split    → 120 train / 30 test
Feature Scaling     → Mean=0, Variance=1
Elbow Method        → Optimal K = 3
Model trained       → KNN (K=3)
Accuracy            → 100.00%
F1 Score            → 1.0000
```

---

## Key Learnings

| Insight | Explanation |
|:---|:---|
| Why scaling matters | KNN measures distance — large-scale features dominate unfairly without scaling |
| Why F1 over accuracy | Accuracy is misleading on imbalanced data; F1 balances precision and recall |
| Why shuffle before split | Iris is ordered by class — without shuffle, test set would only contain one species |
| Elbow method | K=1 overfits noise; K=100 underfits; the elbow finds the sweet spot |

---

## Author

**J S Arathy** · AI \& Data Science Student · Kerala, India
GitHub: [arathy-2005](https://github.com/arathy-2005)

*Built as part of the DecodeLabs AI Engineering Internship — Batch 2026*
