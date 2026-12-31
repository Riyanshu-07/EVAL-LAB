from fastapi import FastAPI, UploadFile, File, Form
from sklearn.datasets import load_breast_cancer
import pandas as pd
import io
from backend.core.pipelines import compare_pipelines
from backend.core.detectors import run_all_detectors
from backend.core.sweep import run_svc_sweep
from backend.core.benchmarks import load_benchmark

app = FastAPI(title="EvalLab API", version="0.1.0")


@app.get("/")
def health_check():
    return {"status": "ok", "project": "EvalLab"}


@app.post("/analyze")
async def analyze_dataset(
    model_name: str = Form("SVC"),
    cv_folds: int = Form(5),
    use_demo: bool = Form(True),
    case_study: str = Form("clean_breast_cancer"),
    target_column: str = Form("target"),
    file: UploadFile = File(None),
):
    if use_demo or file is None:
        X, y, dataset_name = load_benchmark(case_study)
    else:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        if target_column not in df.columns:
            return {"error": f"Target column '{target_column}' not found in CSV."}
        X = df.drop(columns=[target_column])
        y = df[target_column]
        dataset_name = file.filename

    comparison = compare_pipelines(X, y, model_name=model_name, cv_folds=cv_folds)
    flags = run_all_detectors(X, y)
    sweep = run_svc_sweep(X, y, cv_folds=cv_folds) if model_name == "SVC" else None

    return {
        "dataset_name": dataset_name,
        "rows": int(X.shape[0]),
        "cols": int(X.shape[1]),
        "comparison": comparison,
        "flags": flags,
        "svc_sweep": sweep,
    }
