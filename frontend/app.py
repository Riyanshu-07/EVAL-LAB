import json
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/analyze"

st.set_page_config(
    page_title="EvalLab — ML Debugger",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Production CSS ---
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
        }
        .hero-sub {
            color: #94a3b8;
            font-size: 1rem;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .diag-card {
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            border-left: 5px solid #475569;
            background-color: #0f172a;
        }
        .diag-high { border-left-color: #ef4444; background-color: rgba(239, 68, 68, 0.08); }
        .diag-medium { border-left-color: #f59e0b; background-color: rgba(245, 158, 11, 0.08); }
        .diag-ok { border-left-color: #22c55e; background-color: rgba(34, 197, 94, 0.08); }
        .badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin-left: 0.5rem;
        }
        .badge-high { background: #ef4444; color: #fff; }
        .badge-medium { background: #f59e0b; color: #000; }
        .badge-ok { background: #22c55e; color: #000; }
        .card-title { font-size: 1.05rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.3rem; }
        .card-msg { font-size: 0.92rem; color: #cbd5e1; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🔬 EvalLab</p>
        <p class="hero-sub">ML Experiment & Data-Leakage Debugger • Pipeline Auditing • Hyperparameter Sensitivity</p>
    </div>
    """,
    unsafe_allow_html=True,
)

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
            "clean_breast_cancer": "🟢 Breast Cancer (Clean Benchmark)",
            "leaky_duplicates": "🔴 Leaky Case Study (Duplicates + Target Proxy)",
            "imbalanced_fraud": "🟡 Imbalanced Fraud (90/10 Split)",
        }[x],
    )
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])
    target_column = st.sidebar.text_input("Target Column Name", value="target")

model_name = st.sidebar.selectbox("Model", ["SVC"])
cv_folds = st.sidebar.slider("CV Folds", min_value=3, max_value=10, value=5)

st.sidebar.divider()
run_btn = st.sidebar.button("🚀 Run Diagnostic", type="primary", use_container_width=True)
st.sidebar.caption("Connected to FastAPI backend at `127.0.0.1:8000`")

# --- Session State so UI persists across tab interactions ---
if "report" not in st.session_state:
    st.session_state.report = None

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

            if "error" in report:
                st.error(report["error"])
                st.stop()
            st.session_state.report = report
        except Exception as e:
            st.error(f"Could not connect to FastAPI backend at `{API_URL}`.\n\nError: {e}")
            st.info("Make sure `uvicorn backend.main:app --reload` is running in another terminal.")
            st.stop()

report = st.session_state.report

# --- Empty State / Onboarding ---
if report is None:
    st.markdown("### How to use EvalLab")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**1. Select Dataset**\n\nPick a pre-loaded benchmark (Clean, Leaky, or Imbalanced) or upload your own CSV.")
    with c2:
        st.info("**2. Run Diagnostic**\n\nClick **Run Diagnostic** in the sidebar to trigger the FastAPI analysis engine.")
    with c3:
        st.info("**3. Inspect & Export**\n\nAudit leakage flags, compare Leaky vs. Clean CV, inspect the heatmap, and export JSON.")
    st.stop()

# --- Report Header + Export Button ---
h_col1, h_col2 = st.columns([4, 1])
with h_col1:
    st.success(f"Diagnostic Report ready for **{report['dataset_name']}** ({report['rows']} rows × {report['cols']} cols)")
with h_col2:
    st.download_button(
        label="⬇️ Export JSON",
        data=json.dumps(report, indent=2),
        file_name=f"evallab_report_{case_study}.json",
        mime="application/json",
        use_container_width=True,
    )

# --- 3 Clean Tabs ---
tab1, tab2, tab3 = st.tabs([
    "📊 Overview & Pipeline Audit",
    "🚨 Leakage & Fit Health",
    "🔥 Hyperparameter Heatmap",
])

# === TAB 1: Overview & Pipeline Audit ===
with tab1:
    comp = report["comparison"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dataset Shape", f"{report['rows']} × {report['cols']}")
    k2.metric("Leaky CV Mean", f"{comp['leaky_cv_mean']:.4f}", delta=f"± {comp['leaky_cv_std']:.4f}", delta_color="off")
    k3.metric("Clean CV Mean", f"{comp['clean_cv_mean']:.4f}", delta=f"± {comp['clean_cv_std']:.4f}", delta_color="off")
    k4.metric("Inflation Delta", f"{comp['inflation_delta']:+.4f}")

    st.info(f"**Pipeline Verdict:** {comp['verdict']}")

    bar_fig = go.Figure(
        data=[
            go.Bar(
                name="CV Accuracy",
                x=["Leaky Pipeline (Pre-CV Scaling)", "Clean Pipeline (In-Fold Scaling)"],
                y=[comp["leaky_cv_mean"], comp["clean_cv_mean"]],
                error_y=dict(type="data", array=[comp["leaky_cv_std"], comp["clean_cv_std"]], visible=True),
                marker_color=["#ef4444", "#22c55e"],
                text=[f"{comp['leaky_cv_mean']:.2%}", f"{comp['clean_cv_mean']:.2%}"],
                textposition="outside",
            )
        ]
    )
    bar_fig.update_layout(
        title="Leaky vs. Clean Pipeline Accuracy (with ± Std Dev)",
        yaxis_title="Mean CV Accuracy",
        yaxis=dict(range=[max(0.0, min(comp["leaky_cv_mean"], comp["clean_cv_mean"]) - 0.1), 1.05]),
        height=380,
        margin=dict(l=40, r=40, t=50, b=40),
        template="plotly_dark",
    )
    st.plotly_chart(bar_fig, use_container_width=True)

# === TAB 2: Leakage & Fit Health ===
with tab2:
    high_count = sum(1 for f in report["flags"] if f["severity"] == "HIGH")
    med_count = sum(1 for f in report["flags"] if f["severity"] == "MEDIUM")
    ok_count = sum(1 for f in report["flags"] if f["severity"] == "OK")

    s1, s2, s3 = st.columns(3)
    s1.metric("🔴 High Alerts", high_count)
    s2.metric("🟡 Medium Warnings", med_count)
    s3.metric("🟢 Passed Checks", ok_count)
    st.divider()

    for flag in report["flags"]:
        sev = flag["severity"]
        cls = "diag-high" if sev == "HIGH" else ("diag-medium" if sev == "MEDIUM" else "diag-ok")
        badge_cls = "badge-high" if sev == "HIGH" else ("badge-medium" if sev == "MEDIUM" else "badge-ok")
        st.markdown(
            f"""
            <div class="diag-card {cls}">
                <div class="card-title">{flag['check_name']}<span class="badge {badge_cls}">{sev}</span></div>
                <p class="card-msg">{flag['message']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# === TAB 3: Hyperparameter Heatmap ===
with tab3:
    sweep = report.get("svc_sweep")
    if sweep:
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
            title="SVC Hyperparameter Sensitivity Matrix (C vs. Gamma)",
            xaxis_title="Gamma",
            yaxis_title="C (Regularization)",
            height=450,
            margin=dict(l=40, r=40, t=50, b=40),
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Hyperparameter sweep is currently available for the `SVC` model.")
