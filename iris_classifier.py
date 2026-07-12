# ============================================================
#  DecodeLabs AI Engineering Internship | Batch 2026
#  Project 2: Data Classification Using AI
#  Algorithm : K-Nearest Neighbors (KNN)
#  Dataset   : Iris Benchmark (150 samples, 3 classes, 4 features)
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)

# ── STEP 1 │ LOAD & UNDERSTAND THE DATASET ──────────────────
print("=" * 55)
print("  DecodeLabs Project 2 — Iris Data Classification")
print("=" * 55)

iris = load_iris()
X = iris.data          # features: sepal length/width, petal length/width
y = iris.target        # labels : 0=Setosa, 1=Versicolor, 2=Virginica
class_names = iris.target_names

df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = [class_names[i] for i in y]

print("\n📊 Dataset Overview")
print(f"   Samples    : {X.shape[0]}")
print(f"   Features   : {X.shape[1]}")
print(f"   Classes    : {list(class_names)}")
print("\n   First 5 rows:")
print(df.head().to_string(index=False))
print("\n   Class distribution:")
print(df["species"].value_counts().to_string())

# ── STEP 2 │ TRAIN-TEST SPLIT (80 / 20) ─────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"\n✂️  Train-Test Split")
print(f"   Training samples : {len(X_train)}")
print(f"   Testing  samples : {len(X_test)}")

# ── STEP 3 │ FEATURE SCALING (StandardScaler) ───────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit ONLY on train
X_test_scaled  = scaler.transform(X_test)         # transform test

print("\n⚖️  Feature Scaling applied  →  Mean=0, Variance=1")

# ── STEP 4 │ FIND OPTIMAL K (Elbow Method) ──────────────────
error_rates = []
k_range = range(1, 21)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    preds = knn.predict(X_test_scaled)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = int(np.argmin(error_rates)) + 1
print(f"\n🔍 Elbow Method → Optimal K = {optimal_k}")

# ── STEP 5 │ TRAIN THE MODEL ────────────────────────────────
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train_scaled, y_train)
print(f"\n🤖 KNN Model trained with K={optimal_k}")

# ── STEP 6 │ PREDICT ────────────────────────────────────────
predictions = model.predict(X_test_scaled)

# ── STEP 7 │ EVALUATE ───────────────────────────────────────
accuracy = accuracy_score(y_test, predictions)
f1       = f1_score(y_test, predictions, average="weighted")
cm       = confusion_matrix(y_test, predictions)

print("\n" + "=" * 55)
print("  📈 MODEL PERFORMANCE")
print("=" * 55)
print(f"  Accuracy  : {accuracy * 100:.2f}%")
print(f"  F1 Score  : {f1:.4f}")
print("\n  Classification Report:")
print(classification_report(y_test, predictions, target_names=class_names))

# ── STEP 8 │ VISUALISATIONS ─────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(
    "DecodeLabs Project 2 — KNN Iris Classification",
    fontsize=15, fontweight="bold", color="#1a2e52"
)

# (a) Elbow Curve
axes[0].plot(k_range, error_rates, marker="o", color="#1a2e52", linewidth=2)
axes[0].axvline(x=optimal_k, color="#e05c00", linestyle="--",
                label=f"Optimal K={optimal_k}")
axes[0].set_title("Elbow Curve — Choosing K", fontweight="bold")
axes[0].set_xlabel("K Value")
axes[0].set_ylabel("Error Rate")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# (b) Confusion Matrix
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names,
    ax=axes[1], linewidths=0.5
)
axes[1].set_title("Confusion Matrix", fontweight="bold")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

# (c) Feature scatter: Petal Length vs Petal Width (most discriminating)
colors = ["#4e8ecb", "#e05c00", "#2ca02c"]
for idx, (cls, color) in enumerate(zip(class_names, colors)):
    mask = y == idx
    axes[2].scatter(
        X[mask, 2], X[mask, 3],
        label=cls, color=color, alpha=0.7, edgecolors="white", s=60
    )
axes[2].set_title("Petal Length vs Petal Width", fontweight="bold")
axes[2].set_xlabel("Petal Length (cm)")
axes[2].set_ylabel("Petal Width  (cm)")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
output_dir = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "iris_results.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close()

# ── STEP 9 │ PREDICTION ON NEW DATA ─────────────────────────
print("=" * 55)
print("  🌸 PREDICT ON NEW SAMPLES")
print("=" * 55)
new_samples = np.array([
    [5.1, 3.5, 1.4, 0.2],   # likely Setosa
    [6.0, 2.9, 4.5, 1.5],   # likely Versicolor
    [6.7, 3.1, 5.6, 2.4],   # likely Virginica
])
new_scaled   = scaler.transform(new_samples)
new_preds    = model.predict(new_scaled)
new_proba    = model.predict_proba(new_scaled)

headers = ["SepalL", "SepalW", "PetalL", "PetalW", "Prediction", "Confidence"]
print(f"\n  {'SepalL':>7} {'SepalW':>7} {'PetalL':>7} {'PetalW':>7}  "
      f"{'Prediction':<14} {'Confidence'}")
print("  " + "-" * 60)
for sample, pred, proba in zip(new_samples, new_preds, new_proba):
    conf = f"{max(proba)*100:.1f}%"
    print(f"  {sample[0]:>7.1f} {sample[1]:>7.1f} {sample[2]:>7.1f} "
          f"{sample[3]:>7.1f}  {class_names[pred]:<14} {conf}")

print("\n✅ Chart saved → iris_results.png")
print("=" * 55)
