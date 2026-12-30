import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def run_svc_sweep(X, y, cv_folds: int = 5) -> dict:
    """
    Runs a compact SVC (RBF kernel) hyperparameter sweep across C and gamma
    inside a clean Pipeline to prevent data leakage.
    Returns a 2D accuracy matrix ready for Plotly heatmap visualization.
    """
    c_values = [0.1, 1, 10, 100]
    gamma_values = ["scale", "auto", 0.01, 0.1, 1]
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    matrix = []
    best_score = -1.0
    best_params = {}
    worst_score = 2.0
    worst_params = {}

    for c in c_values:
        row = []
        for g in gamma_values:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel="rbf", C=c, gamma=g, random_state=42)),
            ])
            scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
            mean_acc = round(float(np.mean(scores)), 4)
            row.append(mean_acc)

            if mean_acc > best_score:
                best_score = mean_acc
                best_params = {"C": c, "gamma": str(g)}
            if mean_acc < worst_score:
                worst_score = mean_acc
                worst_params = {"C": c, "gamma": str(g)}
        matrix.append(row)

    return {
        "c_values": [str(c) for c in c_values],
        "gamma_values": [str(g) for g in gamma_values],
        "accuracy_matrix": matrix,
        "best_score": best_score,
        "best_params": best_params,
        "worst_score": worst_score,
        "worst_params": worst_params,
        "collapse_gap": round(best_score - worst_score, 4),
    }
