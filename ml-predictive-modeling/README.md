# 🤖 Predictive Modeling Using Machine Learning

A clean, end-to-end supervised learning pipeline that trains, evaluates, and compares
**Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers on the
UCI Breast Cancer dataset — complete with rich visualizations and saved model artifacts.

---

## 📁 Project Structure

```
ml-predictive-modeling/
├── src/
│   ├── train.py          # Full training & evaluation pipeline
│   └── predict.py        # Inference on new data using saved models
├── tests/
│   └── test_pipeline.py  # 11 pytest unit tests
├── data/                 # Auto-generated train/test CSVs
├── models/               # Saved .pkl model & scaler files
├── results/              # All generated plots + metrics JSON
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/ml-predictive-modeling.git
cd ml-predictive-modeling

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train all models & generate visualizations
python src/train.py

# 4. Run predictions with the best model
python src/predict.py --model random_forest --input data/test.csv

# 5. Run all tests
pytest tests/ -v
```

---

## 📊 Results

| Model               | Test Accuracy | AUC-ROC | F1 Score |
|---------------------|:-------------:|:-------:|:--------:|
| Logistic Regression | ~0.965        | ~0.996  | ~0.972   |
| Decision Tree       | ~0.921        | ~0.962  | ~0.934   |
| **Random Forest**   | **~0.974**    |**~0.999**|**~0.979**|

> 🏆 **Random Forest** achieves the highest AUC-ROC, making it the recommended model.

---

## 📈 Visualizations Generated

| File | Description |
|------|-------------|
| `results/confusion_matrices.png` | Confusion matrix for each model |
| `results/roc_curves.png` | Overlaid ROC curves with AUC scores |
| `results/feature_importance.png` | Top 15 features (Random Forest) |
| `results/model_comparison.png` | Grouped bar chart: Accuracy / AUC / F1 |
| `results/cv_boxplot.png` | 5-fold CV score distribution (box plot) |

---

## 🔍 Key Concepts Demonstrated

- **Supervised Learning** — binary classification on real medical data
- **Preprocessing** — `StandardScaler` fit on train, applied to test (no leakage)
- **Cross-Validation** — `StratifiedKFold` (5-fold) for robust evaluation
- **Model Persistence** — `joblib` saves trained models for reuse
- **Evaluation Metrics** — Accuracy, F1, AUC-ROC, Confusion Matrix
- **Visualizations** — Confusion matrices, ROC curves, feature importances

---

## 🗃️ Dataset

**Breast Cancer Wisconsin (Diagnostic)** — UCI / scikit-learn built-in  
569 samples · 30 numeric features · binary target (malignant / benign)

---

## 📄 License

MIT — free to use, modify, and distribute.
