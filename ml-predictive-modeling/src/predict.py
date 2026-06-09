"""
predict.py — Run inference using a saved model.

Usage:
    python src/predict.py --model random_forest --input data/test.csv
"""

import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer


def load_model(model_name: str):
    path = f"models/{model_name.lower().replace(' ', '_')}.pkl"
    return joblib.load(path)


def predict(model_name: str, input_csv: str):
    raw    = load_breast_cancer()
    scaler = joblib.load("models/scaler.pkl")
    model  = load_model(model_name)

    df     = pd.read_csv(input_csv)
    if "target" in df.columns:
        y_true = df.pop("target")
    else:
        y_true = None

    X_scaled = scaler.transform(df[raw.feature_names])
    y_pred   = model.predict(X_scaled)
    y_proba  = model.predict_proba(X_scaled)[:, 1]

    out = df.copy()
    out["predicted_label"] = [raw.target_names[p] for p in y_pred]
    out["confidence"]      = np.round(y_proba, 4)
    if y_true is not None:
        out["actual_label"] = [raw.target_names[t] for t in y_true]

    print(f"\n🔮 Predictions using [{model_name}] on {len(out)} samples\n")
    print(out[["predicted_label", "confidence"] +
              (["actual_label"] if y_true is not None else [])].head(10).to_string(index=False))

    out_path = f"results/predictions_{model_name.replace(' ', '_')}.csv"
    out.to_csv(out_path, index=False)
    print(f"\n✅ Full predictions saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random_forest",
                        choices=["logistic_regression", "decision_tree", "random_forest"])
    parser.add_argument("--input", default="data/test.csv")
    args = parser.parse_args()
    predict(args.model, args.input)
