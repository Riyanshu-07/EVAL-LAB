import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/analyze"

st.set_page_config(
    page_title="EvalLab — ML Debugger",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 EvalLab — ML Experiment & Data-Leakage Debugger")
st.caption("Stress-test your ML pipelines, detect silent data leakage, and inspect hyperparameter stability.")

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Experiment Controls")
source = st.sidebar.radio("Data Source", ["Pre-loaded Case Study", "Upload CSV"])

case_study = "clean_breast_cancer"
uploaded_file = None
target_column = "target"

if source == "Pre-loaded Case Study":
    case_study = st.sidebar.selectbox(
        "Select Benchmark",
        ["clean_breast_cancer", "leaky_duplicates", "imbalanced_fraud"],
        format_func=lambda x: {
            "clean_breast_cancer": "Breast Cancer (Clean Benchmark)",
            "leaky_duplicates": "Leaky Case Study (Duplicates + Target Proxy)",
            "imbalanced_fraud": "Imbalanced Fraud (90/10 Split)",
        }[x],
    )
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])
    target_column = st.sidebar.text_input("Target Column Name", value="target")

model_name = st.sidebar.selectbox("Model", ["SVC"])
cv_folds = st.sidebar.slider("CV Folds", min_value=3, max_value=10, value=5)

run_btn = st.sidebar.button("🚀 Run Diagnostic", type="primary", use_container_width=True)

# --- Main Action ---
if run_btn:
    with st.spinner("Running pipeline comparison, leakage detectors & SVC sweep..."):
        try:
            data = {
                "model_name": model_name,
                "cv_folds": str(cv_folds),
                "use_demo": "true" if source == "Pre-loaded Case Study" else "false",
                "case_study": case_study,
                "target_column": target_column,
            }
            files = None
            if source == "Upload CSV":
                if uploaded_file is None:
                    st.error("Please upload a CSV file first.")
                    st.stop()
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}

            resp = requests.post(API_URL, data=data, files=files, timeout=60)
            resp.raise_for_status()
            report = resp.json()
        except Exception as e:
            st.error(f"Could not connect to FastAPI backend at `{API_URL}`.\n\nError: {e}")
            st.info("Make sure `uvicorn backend.main:app --reload` is running in another terminal.")
            st.stop()

    if "error" in report:
        st.error(report["error"])
        st.stop()

    st.success(f"Diagnostic complete for **{report['dataset_name']}** ({report['rows']} rows × {report['cols']} cols)")

    # --- Top KPI Row ---
    comp = report["comparison"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Shape", f"{report['rows']} × {report['cols']}")
    col2.metric("Leaky CV Mean", f"{comp['leaky_cv_mean']:.4f}")
    col3.metric("Clean CV Mean", f"{comp['clean_cv_mean']:.4f}")
    col4.metric("Inflation Delta", f"{comp['inflation_delta']:+.4f}")

    st.caption(f"**Pipeline Verdict:** {comp['verdict']}")
    st.divider()

    # --- Diagnostic Flags ---
    st.subheader("🚨 Diagnostic Flags")
    for flag in report["flags"]:
        sev = flag["severity"]
        label = f"**{flag['check_name']}** ({sev}) — {flag['message']}"
        if sev == "HIGH":
            st.error(label)
        elif sev == "MEDIUM":
            st.warning(label)
        else:
            st.success(label)

    # --- SVC Hyperparameter Sensitivity Heatmap ---
    sweep = report.get("svc_sweep")
    if sweep:
        st.divider()
        st.subheader("🔥 SVC Hyperparameter Sensitivity (C vs Gamma)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Best CV Accuracy", f"{sweep['best_score']:.2%}")
        m2.metric("Worst CV Accuracy", f"{sweep['worst_score']:.2%}")
        m3.metric("Collapse Gap", f"{sweep['collapse_gap']:.2%}")

        fig = go.Figure(
            data=go.Heatmap(
                z=sweep["accuracy_matrix"],
                x=[str(g) for g in sweep["gamma_values"]],
                y=[str(c) for c in sweep["c_values"]],
                colorscale="RdYlGn",
                text=[[f"{v:.2%}" for v in row] for row in sweep["accuracy_matrix"]],
                texttemplate="%{text}",
                colorbar=dict(title="CV Acc"),
            )
        )
        fig.update_layout(
            xaxis_title="Gamma",
            yaxis_title="C (Regularization)",
            height=420,
            margin=dict(l=40, r=40, t=30, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Select a benchmark case study (or upload a CSV) from the left sidebar and click **🚀 Run Diagnostic**.")
