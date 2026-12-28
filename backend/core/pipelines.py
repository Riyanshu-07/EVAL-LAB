import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def get_model(model_name: str):
    models = {
        "SVC": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    }
    if model_name not in models:
        raise ValueError(f"Unsupported model: {model_name}. Choose from {list(models.keys())}")
    return models[model_name]

                                            

def compare_pipelines(X, y, model_name: str = "SVC", cv_folds: int = 5) -> dict:
    """
    Runs a leaky pipeline (scaling before CV) vs a clean sklearn Pipeline
    (scaling strictly inside each CV fold) and computes the inflation delta.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    base_model = get_model(model_name)

    # 1. LEAKY PIPELINE (Bug: scaler sees validation fold stats before splitting)
    scaler = StandardScaler()
    X_scaled_leaky = scaler.fit_transform(X)
    leaky_scores = cross_val_score(base_model, X_scaled_leaky, y, cv=cv, scoring="accuracy")

    # 2. CLEAN PIPELINE (Production standard: scaler fits only on each train fold)
    clean_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", get_model(model_name)),
    ])
    clean_scores = cross_val_score(clean_pipe, X, y, cv=cv, scoring="accuracy")

    leaky_mean = float(np.mean(leaky_scores))
    leaky_std = float(np.std(leaky_scores))
    clean_mean = float(np.mean(clean_scores))
    clean_std = float(np.std(clean_scores))
    delta = round(leaky_mean - clean_mean, 4)

    if delta > 0.005:
        verdict = f"LEAKAGE DETECTED: Pre-CV scaling inflated accuracy by +{delta * 100:.2f}%."
    elif delta > 0:
        verdict = f"MINOR DRIFT: Pre-CV scaling nudged accuracy by +{delta * 100:.2f}% (still unsafe practice)."
    else:
        verdict = "No numeric inflation on this split, but pre-CV scaling is still a data leakage bug."

    return {
        "model_name": model_name,
        "cv_folds": cv_folds,
        "leaky_cv_mean": round(leaky_mean, 4),
        "leaky_cv_std": round(leaky_std, 4),
        "clean_cv_mean": round(clean_mean, 4),
        "clean_cv_std": round(clean_std, 4),
        "inflation_delta": delta,
        "verdict": verdict,
    }
