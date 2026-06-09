"""
Unit tests for the ML pipeline
Run: pytest tests/
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


@pytest.fixture(scope="module")
def prepared_data():
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = pd.Series(raw.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train.values, y_test.values


# ── Data integrity ────────────────────────────────────────────────────────────
def test_data_shape():
    raw = load_breast_cancer()
    assert raw.data.shape == (569, 30)

def test_no_missing_values():
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    assert X.isnull().sum().sum() == 0

def test_binary_target():
    raw = load_breast_cancer()
    assert set(np.unique(raw.target)) == {0, 1}

def test_train_test_split_sizes(prepared_data):
    X_train_s, X_test_s, y_train, y_test = prepared_data
    total = len(y_train) + len(y_test)
    assert abs(len(y_test) / total - 0.2) < 0.02

def test_scaler_mean_near_zero(prepared_data):
    X_train_s, _, _, _ = prepared_data
    assert np.abs(X_train_s.mean(axis=0)).max() < 1e-10

def test_scaler_std_near_one(prepared_data):
    X_train_s, _, _, _ = prepared_data
    assert np.abs(X_train_s.std(axis=0) - 1.0).max() < 1e-9


# ── Model performance ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("ModelClass,kwargs,min_acc,min_auc", [
    (LogisticRegression,    {"max_iter": 1000, "random_state": 42}, 0.93, 0.98),
    (DecisionTreeClassifier,{"max_depth": 5,   "random_state": 42}, 0.90, 0.90),
    (RandomForestClassifier,{"n_estimators": 100, "random_state": 42}, 0.95, 0.99),
])
def test_model_accuracy_and_auc(prepared_data, ModelClass, kwargs, min_acc, min_auc):
    X_train_s, X_test_s, y_train, y_test = prepared_data
    model = ModelClass(**kwargs)
    model.fit(X_train_s, y_train)
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    assert accuracy_score(y_test, y_pred) >= min_acc, \
        f"{ModelClass.__name__} accuracy too low"
    assert roc_auc_score(y_test, y_proba) >= min_auc, \
        f"{ModelClass.__name__} AUC too low"

def test_predictions_are_binary(prepared_data):
    X_train_s, X_test_s, y_train, _ = prepared_data
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    assert set(np.unique(preds)).issubset({0, 1})

def test_probabilities_in_range(prepared_data):
    X_train_s, X_test_s, y_train, _ = prepared_data
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train_s, y_train)
    proba = model.predict_proba(X_test_s)
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)

def test_feature_importances_sum_to_one(prepared_data):
    X_train_s, _, y_train, _ = prepared_data
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train_s, y_train)
    assert abs(model.feature_importances_.sum() - 1.0) < 1e-9
