import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification


def load_benchmark(case_name: str):
    """Returns (X, y, display_name) for pre-loaded EvalLab demo case studies."""
    if case_name == "leaky_duplicates":
        data = load_breast_cancer(as_frame=True)
        X, y = data.data.copy(), data.target.copy()
        # Inject duplicate rows
        X = pd.concat([X, X.iloc[:40]], ignore_index=True)
        y = pd.concat([y, y.iloc[:40]], ignore_index=True)
        # Inject a target-leaking feature
        rng = np.random.default_rng(42)
        X["leaked_target_proxy"] = y + rng.normal(0, 0.05, size=len(y))
        return X, y, "Leaky Case Study (Duplicates + Target Proxy)"

    if case_name == "imbalanced_fraud":
        X_arr, y_arr = make_classification(
            n_samples=600,
            n_features=12,
            n_informative=6,
            weights=[0.90, 0.10],
            random_state=42,
        )
        X = pd.DataFrame(X_arr, columns=[f"feature_{i}" for i in range(12)])
        y = pd.Series(y_arr, name="target")
        return X, y, "Imbalanced Fraud Case Study (90/10 Split)"

    # Default clean benchmark
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target, "Breast Cancer (Clean Benchmark)"
