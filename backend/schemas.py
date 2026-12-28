from pydantic import BaseModel
from typing import List, Optional


class PipelineComparison(BaseModel):
    model_name: str
    cv_folds: int
    leaky_cv_mean: float
    leaky_cv_std: float
    clean_cv_mean: float
    clean_cv_std: float
    inflation_delta: float  # leaky - clean (positive = fake inflation!)
    verdict: str


class DiagnosticFlag(BaseModel):
    check_name: str
    severity: str  # "HIGH", "MEDIUM", "OK"
    message: str


class DiagnosticReport(BaseModel):
    dataset_rows: int
    dataset_cols: int
    comparison: PipelineComparison
    flags: List[DiagnosticFlag] = []
    recommendation: Optional[str] = None
