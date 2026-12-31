import pandas as pd
import numpy as np
from typing import List, Dict
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def check_duplicate_leakage(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Dict:
    """Checks for exact duplicate rows shared between train and test splits."""
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y if y.nunique() > 1 else None
    )
    train_hashes = set(pd.util.hash_pandas_object(X_train, index=False))
    test_hashes = pd.util.hash_pandas_object(X_test, index=False)
    overlap_count = int(sum(h in train_hashes for h in test_hashes))

    if overlap_count > 0:
        return {
            "check_name": "Duplicate Row Leakage",
            "severity": "HIGH",
            "message": f"Found {overlap_count} duplicate rows appearing in both train and test splits. Remove duplicates before splitting.",
        }
    return {
        "check_name": "Duplicate Row Leakage",
        "severity": "OK",
        "message": "No duplicate rows detected across train/test split.",
    }


def check_target_leakage(X: pd.DataFrame, y: pd.Series, threshold: float = 0.95) -> Dict:
    """Flags numeric features with abnormally high correlation to the target."""
    y_numeric = pd.Series(pd.factorize(y)[0], index=y.index)
    numeric_cols = X.select_dtypes(include=[np.number]).columns

    suspicious = []
    for col in numeric_cols:
        corr = X[col].corr(y_numeric)
        if pd.notna(corr) and abs(corr) >= threshold:
            suspicious.append(f"{col} (r={corr:.3f})")

    if suspicious:
        return {
            "check_name": "Target Correlation Leakage",
            "severity": "HIGH",
            "message": f"Suspiciously high correlation with target: {', '.join(suspicious)}. Verify these features are available at inference time.",
        }
    return {
        "check_name": "Target Correlation Leakage",
        "severity": "OK",
        "message": f"No numeric features exceed |r| >= {threshold} correlation with target.",
    }


def check_class_imbalance(y: pd.Series) -> Dict:
    """Checks target class distribution to warn when accuracy may be misleading."""
    counts = y.value_counts(normalize=True)
    min_ratio = float(counts.min())
    min_class = counts.idxmin()

    if min_ratio < 0.20:
        return {
            "check_name": "Class Imbalance",
            "severity": "HIGH",
            "message": f"Severe imbalance: minority class '{min_class}' is only {min_ratio * 100:.1f}%. Use F1-score or ROC-AUC instead of accuracy.",
        }
    elif min_ratio < 0.35:
        return {
            "check_name": "Class Imbalance",
            "severity": "MEDIUM",
            "message": f"Moderate imbalance: minority class '{min_class}' is {min_ratio * 100:.1f}%. Track F1-score alongside accuracy.",
        }
    return {
        "check_name": "Class Imbalance",
        "severity": "OK",
        "message": f"Classes are reasonably balanced (minority class: {min_ratio * 100:.1f}%).",
    }


def run_all_detectors(X: pd.DataFrame, y: pd.Series) -> List[Dict]:
    """Runs all data-quality, leakage, and fit-health diagnostic checks."""
    return [
        check_duplicate_leakage(X, y),
        check_target_leakage(X, y),
        check_class_imbalance(y),
        check_fit_health(X, y),
    ]


def check_fit_health(X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict:
    """Compares training vs. CV accuracy inside a clean Pipeline to detect overfitting or underfitting."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=1, gamma="scale", random_state=42)),
    ])
    scores = cross_validate(pipe, X, y, cv=cv, scoring="accuracy", return_train_score=True)
    train_acc = float(np.mean(scores["train_score"]))
    val_acc = float(np.mean(scores["test_score"]))
    gap = train_acc - val_acc

    if train_acc < 0.70 and val_acc < 0.70:
        severity = "HIGH"
        verdict = "Underfitting"
        msg = f"Both train ({train_acc:.2%}) and CV ({val_acc:.2%}) scores are low. Model may be too simple or features lack signal."
    elif gap > 0.10:
        severity = "HIGH"
        verdict = "Overfitting"
        msg = f"Large train/CV gap ({gap:.2%}). Train={train_acc:.2%}, CV={val_acc:.2%}. Consider stronger regularization or simpler model."
    elif gap > 0.05:
        severity = "MEDIUM"
        verdict = "Mild Overfitting"
        msg = f"Moderate train/CV gap ({gap:.2%}). Train={train_acc:.2%}, CV={val_acc:.2%}."
    else:
        severity = "OK"
        verdict = "Balanced Fit"
        msg = f"Healthy fit. Train={train_acc:.2%}, CV={val_acc:.2%} (gap={gap:.2%})."

    return {
        "check_name": f"Fit Health ({verdict})",
        "severity": severity,
        "message": msg,
        "train_score": round(train_acc, 4),
        "val_score": round(val_acc, 4),
        "gap": round(gap, 4),
    }
