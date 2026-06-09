"""
Predictive Modeling Pipeline
Trains and evaluates multiple ML models: Logistic Regression, Decision Tree, Random Forest
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score
)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Styling ────────────────────────────────────────────────────────────────────
PALETTE = {
    "Logistic Regression": "#4C72B0",
    "Decision Tree":       "#DD8452",
    "Random Forest":       "#55A868",
}
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d27",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "#e0e0e0",
    "xtick.color":      "#aaa",
    "ytick.color":      "#aaa",
    "text.color":       "#e0e0e0",
    "grid.color":       "#2a2d3a",
    "grid.linestyle":   "--",
    "font.family":      "DejaVu Sans",
})

os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

# ── 1. Load & Prepare Data ─────────────────────────────────────────────────────
print("=" * 60)
print("  PREDICTIVE MODELING — Breast Cancer Dataset")
print("=" * 60)

raw = load_breast_cancer()
X = pd.DataFrame(raw.data, columns=raw.feature_names)
y = pd.Series(raw.target, name="target")

print(f"\n📊 Dataset  : {X.shape[0]} samples, {X.shape[1]} features")
print(f"   Classes  : {dict(zip(raw.target_names, np.bincount(y)))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler   = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# save processed data
pd.concat([pd.DataFrame(X_train_s, columns=raw.feature_names),
           y_train.reset_index(drop=True)], axis=1).to_csv("data/train.csv", index=False)
pd.concat([pd.DataFrame(X_test_s,  columns=raw.feature_names),
           y_test.reset_index(drop=True)], axis=1).to_csv("data/test.csv",  index=False)
joblib.dump(scaler, "models/scaler.pkl")

# ── 2. Define Models ───────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n🔁 Cross-Validation (5-Fold)\n")
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="accuracy")
    model.fit(X_train_s, y_train)
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)
    f1   = f1_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    results[name] = {
        "model": model, "y_pred": y_pred, "y_proba": y_proba,
        "accuracy": acc, "auc": auc, "f1": f1,
        "cm": cm, "fpr": fpr, "tpr": tpr,
        "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(),
    }
    joblib.dump(model, f"models/{name.lower().replace(' ', '_')}.pkl")
    print(f"  {name:<22}  CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}  "
          f"Test Acc={acc:.4f}  AUC={auc:.4f}  F1={f1:.4f}")

# ── 3. Save Metrics JSON ───────────────────────────────────────────────────────
metrics_out = {
    n: {"accuracy": r["accuracy"], "auc": r["auc"],
        "f1": r["f1"], "cv_mean": r["cv_mean"], "cv_std": r["cv_std"]}
    for n, r in results.items()
}
with open("results/metrics.json", "w") as f:
    json.dump(metrics_out, f, indent=2)

# ── 4. Confusion Matrices ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("#0f1117")

for ax, (name, r) in zip(axes, results.items()):
    color = PALETTE[name]
    cmap  = sns.light_palette(color, as_cmap=True)
    sns.heatmap(r["cm"], annot=True, fmt="d", cmap=cmap, ax=ax,
                linewidths=1, linecolor="#0f1117",
                xticklabels=raw.target_names, yticklabels=raw.target_names,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title(f"{name}\nAcc={r['accuracy']:.3f}  F1={r['f1']:.3f}",
                 fontsize=11, color="#e0e0e0", pad=12)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual",    fontsize=10)

plt.suptitle("Confusion Matrices", fontsize=14, y=1.02, color="white", weight="bold")
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
print("\n✅ Saved: results/confusion_matrices.png")

# ── 5. ROC Curves ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], "--", color="#555", lw=1, label="Random (AUC = 0.50)")

for name, r in results.items():
    ax.plot(r["fpr"], r["tpr"], lw=2.5, color=PALETTE[name],
            label=f"{name}  (AUC = {r['auc']:.4f})")

ax.fill_between([0, 1], [0, 1], alpha=0.05, color="grey")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate",  fontsize=12)
ax.set_title("ROC Curves — Model Comparison", fontsize=14, weight="bold", color="white")
ax.legend(loc="lower right", fontsize=10, framealpha=0.2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/roc_curves.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
print("✅ Saved: results/roc_curves.png")

# ── 6. Feature Importance (Random Forest) ─────────────────────────────────────
rf_model    = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=raw.feature_names)
top15       = importances.nlargest(15).sort_values()

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(top15.index, top15.values, color="#55A868", alpha=0.85, edgecolor="#0f1117")

for bar, val in zip(bars, top15.values):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=8, color="#aaa")

ax.set_xlabel("Importance Score", fontsize=12)
ax.set_title("Top 15 Feature Importances — Random Forest",
             fontsize=13, weight="bold", color="white")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
print("✅ Saved: results/feature_importance.png")

# ── 7. Model Comparison Bar Chart ─────────────────────────────────────────────
metrics_labels = ["accuracy", "auc", "f1"]
model_names    = list(results.keys())
x = np.arange(len(metrics_labels))
width = 0.22

fig, ax = plt.subplots(figsize=(10, 6))
for i, (name, r) in enumerate(results.items()):
    vals = [r[m] for m in metrics_labels]
    offset = (i - 1) * width
    bars = ax.bar(x + offset, vals, width, label=name,
                  color=PALETTE[name], alpha=0.88, edgecolor="#0f1117")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8, color="#ccc")

ax.set_xticks(x)
ax.set_xticklabels(["Accuracy", "AUC-ROC", "F1 Score"], fontsize=12)
ax.set_ylim(0.85, 1.02)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Model Performance Comparison", fontsize=14, weight="bold", color="white")
ax.legend(fontsize=10, framealpha=0.2)
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
print("✅ Saved: results/model_comparison.png")

# ── 8. Cross-Validation Box Plot ──────────────────────────────────────────────
cv_data  = []
cv_names = []
for name, model in models.items():
    scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="accuracy")
    cv_data.append(scores)
    cv_names.append(name)

fig, ax = plt.subplots(figsize=(9, 6))
bp = ax.boxplot(cv_data, patch_artist=True, notch=True,
                medianprops=dict(color="white", linewidth=2))
for patch, name in zip(bp["boxes"], cv_names):
    patch.set_facecolor(PALETTE[name])
    patch.set_alpha(0.8)
for element in ["whiskers", "caps", "fliers"]:
    for item in bp[element]:
        item.set_color("#888")

ax.set_xticklabels(cv_names, fontsize=11)
ax.set_ylabel("CV Accuracy", fontsize=12)
ax.set_title("5-Fold Cross-Validation Score Distribution",
             fontsize=13, weight="bold", color="white")
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/cv_boxplot.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
print("✅ Saved: results/cv_boxplot.png")

# ── 9. Final Classification Reports ───────────────────────────────────────────
print("\n" + "=" * 60)
print("  CLASSIFICATION REPORTS")
print("=" * 60)
for name, r in results.items():
    print(f"\n── {name} ──")
    print(classification_report(y_test, r["y_pred"], target_names=raw.target_names))

best = max(results, key=lambda n: results[n]["auc"])
print(f"\n🏆 Best Model: {best}  (AUC = {results[best]['auc']:.4f})")
print("\n✅ Training complete. All artifacts saved to results/ and models/")
