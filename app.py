"""
Prompt IQ — Explainable Machine Learning Framework for Intelligent Prompt Quality Assessment

Place this file in the project root, beside:
01_Dataset/
03_Source_Code/
05_Model_Results/
requirements.txt

Run:
    python -m streamlit run app.py
"""

from pathlib import Path
import sys
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Prompt IQ | Prompt Intelligence",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "01_Dataset"
SOURCE_DIR = BASE_DIR / "03_Source_Code"
RESULTS_DIR = BASE_DIR / "05_Model_Results"

MODEL_PATH = RESULTS_DIR / "best_model.joblib"
DATASET_PATH = DATA_DIR / "cleaned_dataset.csv"
FEATURES_PATH = DATA_DIR / "selected_features.json"
METRICS_PATH = RESULTS_DIR / "evaluation_metrics.csv"
CV_PATH = RESULTS_DIR / "cv_model_comparison.csv"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

try:
    from data_preprocessing import build_features
except Exception as import_error:
    build_features = None
    PREPROCESSING_IMPORT_ERROR = str(import_error)
else:
    PREPROCESSING_IMPORT_ERROR = None


# ---------------------------------------------------------------------
# VISUAL DESIGN — CLEAN WHITE WORKSPACE
# ---------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: #F7F9FC; color: #172033; }
    [data-testid="stHeader"] { background: rgba(247,249,252,0.92); }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E8EDF5;
    }
    [data-testid="stSidebar"] * { color: #25324A; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: #172033; }
    h1 { letter-spacing: -1.2px; }
    .hero {
        background: linear-gradient(115deg, #FFFFFF 0%, #EEF4FF 100%);
        border: 1px solid #E2EAF8;
        border-radius: 22px;
        padding: 30px 32px;
        margin: 4px 0 22px 0;
    }
    .eyebrow {
        color: #3767C8; font-size: 12px; font-weight: 800;
        letter-spacing: 1.5px; text-transform: uppercase;
    }
    .hero-title {
        color: #15213A; font-family: 'Manrope', sans-serif;
        font-size: clamp(28px, 4vw, 43px); line-height: 1.13;
        font-weight: 800; margin: 9px 0 10px 0;
    }
    .hero-copy { color: #5B6880; font-size: 15px; max-width: 780px; line-height: 1.7; }
    .metric-card {
        background: #FFFFFF; border: 1px solid #E8EDF5;
        border-radius: 16px; padding: 18px 19px; min-height: 112px;
        box-shadow: 0 3px 12px rgba(30,55,90,.035);
    }
    .metric-label { color: #77839A; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .7px; }
    .metric-value { color: #18243B; font-family: 'Manrope',sans-serif; font-size: 29px; font-weight: 800; margin-top: 7px; }
    .metric-note { color: #8994A7; font-size: 11px; margin-top: 2px; }
    .section-kicker { color: #4774CC; font-size: 11px; font-weight: 800; letter-spacing: 1.2px; text-transform: uppercase; }
    .info-card {
        background: #FFFFFF; border: 1px solid #E8EDF5;
        border-radius: 15px; padding: 18px 19px; height: 100%;
    }
    .info-card h4 { margin: 0 0 7px 0; color: #1D2B45; font-size: 16px; }
    .info-card p { color: #66738A; font-size: 13px; line-height: 1.6; margin: 0; }
    .pill {
        display: inline-block; padding: 5px 10px; border-radius: 20px;
        background: #EDF3FF; color: #3767C8; font-size: 11px; font-weight: 700;
    }
    .result-panel {
        background: #FFFFFF; border: 1px solid #E5EAF2; border-radius: 18px;
        padding: 22px; box-shadow: 0 5px 20px rgba(24,45,80,.045);
    }
    .small-muted { color: #77839A; font-size: 12px; }
    div.stButton > button {
        border-radius: 10px; font-weight: 700; min-height: 44px;
        border: 1px solid #2F65C8;
    }
    div[data-testid="stTextArea"] textarea {
        border-radius: 12px; border-color: #DCE4F0; background: #FFFFFF;
    }
    div[data-testid="stSelectbox"] > div > div {
        border-radius: 10px;
    }
    hr { border-color: #E8EDF5; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# DATA AND MODEL LOADING
# ---------------------------------------------------------------------
@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Check that 05_Model_Results/best_model.joblib exists."
        )
    bundle = joblib.load(MODEL_PATH)
    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        selected = bundle.get("features")
        model_name = bundle.get("name", "Trained classifier")
    else:
        model = bundle
        selected = None
        model_name = type(model).__name__

    if selected is None and FEATURES_PATH.exists():
        selected = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    if not selected:
        raise ValueError("Selected feature list is missing from the model bundle and selected_features.json.")
    return model, list(selected), model_name


@st.cache_data
def load_dataset():
    if not DATASET_PATH.exists():
        return None
    return pd.read_csv(DATASET_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return None


@st.cache_data
def load_cv_results():
    if CV_PATH.exists():
        return pd.read_csv(CV_PATH)
    return None


def metric_value(metrics, scope, metric, default=None):
    if metrics is None or not {"scope", "metric", "value"}.issubset(metrics.columns):
        return default
    row = metrics[(metrics["scope"] == scope) & (metrics["metric"] == metric)]
    if row.empty:
        return default
    try:
        return float(row.iloc[0]["value"])
    except (TypeError, ValueError):
        return default


def fmt_pct(value):
    return "—" if value is None else f"{value * 100:.2f}%"


def show_metric(label, value, note=""):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div></div>""",
        unsafe_allow_html=True,
    )


def chart_style(ax, title=None):
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#E9EEF5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#DCE4EF")
    ax.tick_params(colors="#64728A", labelsize=9)
    if title:
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#263650", pad=14)


def show_chart(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """<div style="padding:8px 4px 18px 4px">
        <div style="display:flex;align-items:center;gap:10px">
        <div style="background:#EAF1FF;color:#3265C5;border-radius:12px;padding:9px 12px;font-size:20px;font-weight:900">i</div>
        <div><div style="font-size:21px;font-weight:800;color:#17243D">Prompt IQ</div>
        <div style="font-size:10px;color:#8490A4;letter-spacing:1px">PROMPT INTELLIGENCE</div></div>
        </div></div>""",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Prompt Analyzer",
            "Original vs Improved",
            "Batch Analysis",
            "Prompt History",
            "Explain My Result",
            "PELS Framework",
            "Dataset Explorer",
            "Model Insights",
            "About Prompt IQ",
        ],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**Project status**")
    st.caption("Trained model · PELS dataset · 5 domains")
    st.caption("Academic machine-learning prototype")


# ---------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------
df = load_dataset()
metrics = load_metrics()
cv_results = load_cv_results()

model = selected_features = model_name = None
model_error = None
try:
    model, selected_features, model_name = load_model_bundle()
except Exception as exc:
    model_error = str(exc)


# ---------------------------------------------------------------------
# CONSTANT PROJECT INFORMATION
# ---------------------------------------------------------------------
DOMAINS = {
    "CAREER": ("Career", "Prompts related to professional development, job applications, workplace communication, interviews and career planning."),
    "GEN": ("General", "Broad everyday prompts that do not belong exclusively to another specialised domain."),
    "CREATE": ("Creative", "Prompts for writing, storytelling, content creation, brainstorming, design and other creative tasks."),
    "CODE": ("Coding", "Prompts involving programming, debugging, software development, code explanation and technical problem-solving."),
    "EDU": ("Education", "Prompts for teaching, learning, study support, lesson planning, explanations and educational activities."),
}

CRITERIA = [
    ("C1", "Foundations", "Does the prompt establish a clear purpose, role and task?", "A strong prompt explains what the AI should do and gives it a useful role or starting context.", "Act as a mathematics tutor. Explain quadratic equations to a beginner."),
    ("C2", "Design", "Is the task organised with useful instructions and constraints?", "Looks for deliberate prompt design, such as examples, step sequences, boundaries and constraints.", "Compare the two methods, explain each step and avoid unnecessary jargon."),
    ("C3", "Output Specification", "Does the prompt describe the expected form of the answer?", "Checks whether the requested length, format, structure or tone is specified.", "Give the answer as a five-row table with a short summary."),
    ("C4", "Domain", "Does the prompt provide relevant subject or audience context?", "Considers whether the prompt is grounded in its subject area and intended audience.", "Explain database normalisation using a college student example."),
    ("C5", "Ethics", "Does the prompt show awareness of responsible and safe use?", "Considers instructions that address bias, privacy, fairness, sensitive content or potential harm.", "Avoid stereotypes and do not include personal identifying information."),
    ("C6", "Metacognition", "Does the prompt encourage checking, reflection or awareness of limitations?", "Looks for verification, uncertainty handling, review, assumptions or requests to flag limitations.", "Identify assumptions and flag any facts that need independent verification."),
]

FEATURE_EXPLANATIONS = {
    "word_count": "Number of words in the prompt.",
    "log_word_count": "Log-scaled word count, reducing the influence of very long prompts.",
    "sentence_count": "Number of sentences detected from sentence-ending punctuation.",
    "digit_count": "Number of numeric digits, often associated with quantities or explicit constraints.",
    "cue_total": "Number of different rubric-related cue groups detected in the prompt.",
    "avg_sentence_len": "Average number of words per detected sentence.",
    "lexical_diversity": "Ratio of unique words to total words.",
    "colon_count": "Number of colons, which can be used to introduce lists or structured instructions.",
    "upper_ratio": "Proportion of uppercase characters in the prompt.",
    "avg_word_len": "Average number of characters per word.",
    "domain_EDU": "Indicator that the selected prompt domain is Education.",
    "domain_GEN": "Indicator that the selected prompt domain is General.",
    "comma_count": "Number of commas in the prompt.",
    "cue_verify": "Count of verification and uncertainty-related expressions.",
    "domain_CREATE": "Indicator that the selected prompt domain is Creative.",
    "cue_task_verb": "Count of task-oriented verbs such as explain, write, compare or design.",
    "cue_role": "Count of role or persona framing expressions.",
    "cue_constraint": "Count of constraint or boundary expressions such as must, avoid or without.",
    "cue_length": "Count of length-related specifications such as word or sentence limits.",
    "cue_audience": "Count of audience-related expressions such as beginner, student or customer.",
}


def improve_prompt(original_prompt, domain_code):
    """Create a structured, domain-aware rewrite without an external API."""
    original = original_prompt.strip()
    role_map = {
        "CAREER": "Act as an experienced career development and professional communication advisor.",
        "GEN": "Act as a knowledgeable, clear and practical assistant.",
        "CREATE": "Act as a skilled creative collaborator who can develop original and engaging ideas.",
        "CODE": "Act as an experienced software developer and programming instructor.",
        "EDU": "Act as a patient subject-matter tutor who explains concepts clearly to learners.",
    }
    role = role_map.get(domain_code, role_map["GEN"])
    return (
        f"{role}\n\n"
        f"**Task**\n{original}\n\n"
        "**Guidelines**\n"
        "1. First identify the main objective and address every part of the task.\n"
        "2. Organise the response into clear sections with a logical sequence.\n"
        "3. Use specific, relevant examples where they improve understanding.\n"
        "4. Match the explanation to the intended audience and avoid unnecessary jargon.\n"
        "5. State any important assumptions instead of silently making them.\n"
        "6. Do not invent facts, sources, figures or capabilities. If information is uncertain, say so.\n\n"
        "**Output format**\n"
        "Provide a clear, well-structured response using headings and concise bullet points where appropriate. "
        "Finish with a short summary or actionable next steps when relevant."
    )


def predict_prompt(prompt_text, domain_code):
    """Run the project's trained feature pipeline and classifier for one prompt."""
    if model is None:
        raise RuntimeError(f"Model is unavailable: {model_error}")
    if build_features is None:
        raise RuntimeError(f"Feature extractor is unavailable: {PREPROCESSING_IMPORT_ERROR}")
    text = str(prompt_text).strip()
    if not text:
        raise ValueError("Prompt text cannot be empty.")
    raw = build_features([text], [domain_code])
    model_input = raw.reindex(columns=selected_features, fill_value=0)
    prediction = str(model.predict(model_input)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(model_input)[0]
        classes = [str(x) for x in model.classes_]
        probabilities = {name: float(value) for name, value in zip(classes, values)}
    return {
        "prompt": text,
        "domain": domain_code,
        "prediction": prediction,
        "features": model_input.iloc[0].to_dict(),
        "probabilities": probabilities,
    }


def make_html_report(result):
    """Create a portable HTML report for one prompt analysis."""
    prob_rows = ""
    if result.get("probabilities"):
        prob_rows = "".join(
            f"<tr><td>{name}</td><td>{value:.1%}</td></tr>"
            for name, value in result["probabilities"].items()
        )
    feature_rows = "".join(
        f"<tr><td>{name}</td><td>{float(value):.4f}</td>"
        f"<td>{FEATURE_EXPLANATIONS.get(name, 'Model input feature')}</td></tr>"
        for name, value in result["features"].items()
    )
    prompt = (result["prompt"].replace("&", "&amp;").replace("<", "&lt;")
              .replace(">", "&gt;").replace('"', "&quot;"))
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Prompt IQ Analysis Report</title>
<style>
body{{font-family:Arial,sans-serif;max-width:950px;margin:36px auto;padding:0 22px;color:#1d2b45}}
h1,h2{{color:#18345f}} .result{{padding:18px;border:1px solid #dce5f2;border-radius:12px;background:#f4f7fc}}
table{{border-collapse:collapse;width:100%;margin:12px 0 26px}}th,td{{border:1px solid #dce3ed;padding:9px;text-align:left}}
th{{background:#edf3ff}}pre{{white-space:pre-wrap;background:#f7f9fc;padding:15px;border-radius:8px}}
.small{{color:#65738a;font-size:13px}}
</style></head><body>
<h1>Prompt IQ — Prompt Analysis Report</h1>
<div class="result"><h2>Predicted category: {result["prediction"]}</h2>
<p><b>Domain:</b> {DOMAINS[result["domain"]][0]} ({result["domain"]})</p>
<p class="small">Prediction generated by the trained {model_name} classifier. It is an estimate, not a guarantee.</p></div>
<h2>Analysed prompt</h2><pre>{prompt}</pre>
<h2>Class probability estimates</h2>
<table><tr><th>Category</th><th>Estimated probability</th></tr>{prob_rows}</table>
<h2>Extracted model features</h2>
<table><tr><th>Feature</th><th>Value</th><th>Description</th></tr>{feature_rows}</table>
<p class="small">Prompt IQ evaluates prompt characteristics, not the correctness of an AI-generated answer.
Feature values describe model inputs and are not individual PELS criterion scores.</p>
</body></html>"""


# ---------------------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------------------
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">INTELLIGENT PROMPT ANALYSIS · PROMPT IQ</div>
      <div class="hero-title">Write with intent.<br>Prompt with intelligence.</div>
      <div class="hero-copy">
        Prompt IQ is an explainable machine-learning framework that analyses
        the characteristics of a written prompt and predicts its quality
        category. Explore the dataset, understand the PELS framework and
        inspect how the trained model makes its classification.
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project at a glance")
    c1, c2, c3, c4 = st.columns(4)
    cleaned_count = len(df) if df is not None else 1665
    domain_count = df["domain"].nunique() if df is not None and "domain" in df.columns else 5
    c1.markdown(f'<div class="metric-card"><div class="metric-label">Cleaned prompts</div><div class="metric-value">{cleaned_count:,}</div><div class="metric-note">PELS dataset records</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-label">Domains</div><div class="metric-value">{domain_count}</div><div class="metric-note">Prompt categories</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="metric-card"><div class="metric-label">Evaluation criteria</div><div class="metric-value">06</div><div class="metric-note">PELS dimensions</div></div>', unsafe_allow_html=True)
    acc = metric_value(metrics, "overall", "accuracy", 0.8889)
    c4.markdown(f'<div class="metric-card"><div class="metric-label">Test accuracy</div><div class="metric-value">{fmt_pct(acc)}</div><div class="metric-note">Reported held-out test result</div></div>', unsafe_allow_html=True)

    st.markdown("")
    st.markdown("### What does Prompt IQ do?")
    a, b, c = st.columns(3)
    with a:
        st.markdown('<div class="info-card"><h4>01 · Analyse</h4><p>Accepts a user-written prompt and selected domain, then extracts measurable text characteristics.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="info-card"><h4>02 · Predict</h4><p>Uses the trained Random Forest classifier to assign a Low, Mid or High prompt-quality category.</p></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="info-card"><h4>03 · Explain</h4><p>Displays extracted features and project methodology so users can better understand the analysis.</p></div>', unsafe_allow_html=True)

    st.markdown("### The Prompt IQ workflow")
    flow = st.columns(5)
    workflow = [("01", "PELS dataset"), ("02", "Data cleaning"), ("03", "Feature engineering"), ("04", "ML training"), ("05", "Prompt prediction")]
    for col, (num, label) in zip(flow, workflow):
        with col:
            st.markdown(f'<div class="info-card" style="text-align:center"><div class="section-kicker">{num}</div><h4 style="margin-top:8px">{label}</h4></div>', unsafe_allow_html=True)

    st.info("Start with **Prompt Analyzer** to test a prompt, or open **Dataset Explorer** to understand the data used to develop the model.")
    st.caption("Scope note: Prompt IQ evaluates prompt characteristics. It does not evaluate the factual correctness of an AI-generated answer.")


# ---------------------------------------------------------------------
# PROMPT ANALYZER
# ---------------------------------------------------------------------
elif page == "Prompt Analyzer":
    st.markdown("## Prompt Analyzer")
    st.markdown("Enter a prompt, choose its domain and let the trained model estimate its quality category.")
    st.markdown('<span class="pill">LIVE MODEL INFERENCE</span>', unsafe_allow_html=True)

    if model_error:
        st.error(f"Model could not be loaded: {model_error}")
        st.stop()
    if build_features is None:
        st.error(f"Could not import the project's feature extraction code: {PREPROCESSING_IMPORT_ERROR}")
        st.stop()

    left, right = st.columns([1.55, 1])
    with left:
        prompt_text = st.text_area(
            "Your prompt",
            height=230,
            placeholder="Example: Act as a Python instructor. Explain loops to beginners with two examples and three practice questions.",
            help="Enter the exact prompt you want the model to analyse.",
            key="prompt_input",
        )
        domain_code = st.selectbox(
            "Choose the prompt domain",
            list(DOMAINS.keys()),
            format_func=lambda x: f"{DOMAINS[x][0]} ({x})",
            key="prompt_domain",
        )
        st.caption(DOMAINS[domain_code][1])
        analyse = st.button("✦  Analyse prompt", type="primary", use_container_width=True)
    with right:
        st.markdown("### What happens next?")
        st.markdown('<div class="info-card"><h4>Text feature extraction</h4><p>The same feature-engineering function used during model development converts your prompt into numerical characteristics.</p></div>', unsafe_allow_html=True)
        st.markdown('<div style="height:10px"></div><div class="info-card"><h4>Domain-aware prediction</h4><p>Your selected domain is included in the feature representation, matching the model training design.</p></div>', unsafe_allow_html=True)
        st.markdown('<div style="height:10px"></div><div class="info-card"><h4>Quality category</h4><p>The classifier returns one of three learned categories: Low, Mid or High.</p></div>', unsafe_allow_html=True)

    if analyse:
        if not prompt_text.strip():
            st.warning("Please enter a prompt before analysing.")
        else:
            try:
                raw_features = build_features([prompt_text.strip()], [domain_code])
                model_input = raw_features.reindex(columns=selected_features, fill_value=0)
                prediction = str(model.predict(model_input)[0])
                probabilities = None
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(model_input)[0]
                    classes = [str(x) for x in model.classes_]
                st.session_state["last_analysis"] = {
                    "prompt": prompt_text.strip(),
                    "domain": domain_code,
                    "prediction": prediction,
                    "features": model_input.iloc[0].to_dict(),
                    "probabilities": dict(zip(classes, [float(x) for x in probabilities])) if probabilities is not None else None,
                }
                st.session_state.setdefault("prompt_history", []).append({
                    "prompt": prompt_text.strip(),
                    "domain": domain_code,
                    "predicted_category": prediction,
                })
                st.success("Analysis completed. Open **Explain My Result** for the detailed breakdown.")
                st.markdown("### Prediction")
                color = {"Low": "#D94848", "Mid": "#D18A22", "High": "#21865A"}.get(prediction, "#3265C5")
                st.markdown(
                    f'<div class="result-panel"><div class="section-kicker">MODEL PREDICTION</div>'
                    f'<div style="font-family:Manrope;font-size:42px;font-weight:800;color:{color};margin:6px 0">{prediction}</div>'
                    f'<div class="small-muted">Predicted prompt-quality category · {model_name}</div></div>',
                    unsafe_allow_html=True,
                )
                if probabilities is not None:
                    st.markdown("#### Class probability estimates")
                    prob_df = pd.DataFrame({"Category": classes, "Estimated probability": probabilities})
                    prob_df = prob_df.sort_values("Estimated probability", ascending=False)
                    st.bar_chart(prob_df.set_index("Category"), horizontal=True)
                    st.caption("These are model probability estimates, not a guarantee that the prompt is objectively good or that an AI answer will be correct.")

                st.markdown("---")
                st.markdown("### Prompt improvement")
                if prediction == "High":
                    st.success("This prompt is already classified as High quality. It is suitable to use as written.")
                    st.text_area(
                        "Your prompt",
                        value=prompt_text.strip(),
                        height=160,
                        disabled=True,
                        key="high_quality_prompt_display",
                    )
                else:
                    st.info(
                        f"The model classified this prompt as **{prediction}**. "
                        "Prompt IQ has prepared a more structured version while preserving your original task."
                    )
                    improved_prompt = improve_prompt(prompt_text.strip(), domain_code)
                    st.text_area(
                        "Improved prompt — you can edit it before using",
                        value=improved_prompt,
                        height=300,
                        key="improved_prompt_editor",
                    )
                    st.download_button(
                        "Download improved prompt",
                        data=improved_prompt,
                        file_name="prompt_iq_improved_prompt.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

                    improved_features = build_features([improved_prompt], [domain_code])
                    improved_input = improved_features.reindex(columns=selected_features, fill_value=0)
                    improved_prediction = str(model.predict(improved_input)[0])
                    st.markdown("#### Recheck of the improved prompt")
                    improved_color = {"Low": "#D94848", "Mid": "#D18A22", "High": "#21865A"}.get(improved_prediction, "#3265C5")
                    st.markdown(
                        f'<div class="result-panel"><div class="section-kicker">MODEL RE-EVALUATION</div>'
                        f'<div style="font-family:Manrope;font-size:32px;font-weight:800;color:{improved_color};margin:6px 0">{improved_prediction}</div>'
                        f'<div class="small-muted">The same trained classifier re-analysed the rewritten prompt.</div></div>',
                        unsafe_allow_html=True,
                    )
                    if improved_prediction == "High":
                        st.success("The rewritten prompt is now classified as High quality by the model.")
                    else:
                        st.warning(
                            "The rewrite adds structure, context and verification instructions, but the classifier "
                            "still estimates it as " + improved_prediction + ". Review and edit the prompt to better fit your task."
                        )
                    st.caption(
                        "Improvement method: a local rule-based template adds role, task organisation, constraints and output guidance. "
                        "It does not call an external generative-AI service. The recheck is a model estimate, not proof of better answers."
                    )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")


# ---------------------------------------------------------------------
# ORIGINAL VS IMPROVED PROMPT
# ---------------------------------------------------------------------
elif page == "Original vs Improved":
    st.markdown("## Original vs Improved Prompt")
    st.markdown("Compare the model's assessment of your original prompt with a structured rewrite.")
    if model_error or build_features is None:
        st.error(model_error or PREPROCESSING_IMPORT_ERROR)
        st.stop()

    compare_domain = st.selectbox(
        "Prompt domain", list(DOMAINS.keys()),
        format_func=lambda x: f"{DOMAINS[x][0]} ({x})",
        key="compare_domain",
    )
    original_text = st.text_area(
        "Original prompt", height=170,
        placeholder="Paste the prompt you want to improve...",
        key="compare_original",
    )
    if st.button("Generate comparison", type="primary", use_container_width=True):
        if not original_text.strip():
            st.warning("Enter an original prompt first.")
        else:
            try:
                original_result = predict_prompt(original_text, compare_domain)
                rewrite = improve_prompt(original_text, compare_domain)
                improved_result = predict_prompt(rewrite, compare_domain)
                st.session_state["comparison_result"] = {
                    "original": original_result,
                    "improved": improved_result,
                    "rewrite": rewrite,
                }
            except Exception as exc:
                st.error(f"Comparison could not be completed: {exc}")

    comparison = st.session_state.get("comparison_result")
    if comparison:
        left, right = st.columns(2)
        with left:
            st.markdown("### Original")
            st.markdown(f"**Model category: {comparison['original']['prediction']}**")
            st.text_area("Original text", comparison["original"]["prompt"], height=220, disabled=True, key="compare_original_result")
        with right:
            st.markdown("### Structured rewrite")
            st.markdown(f"**Model category: {comparison['improved']['prediction']}**")
            st.text_area("Edit the improved prompt", comparison["rewrite"], height=220, key="compare_rewrite_editor")
        if st.button("Re-evaluate edited rewrite", use_container_width=True):
            try:
                edited = st.session_state.get("compare_rewrite_editor", comparison["rewrite"])
                updated_result = predict_prompt(edited, compare_domain)
                st.session_state["comparison_result"]["rewrite"] = edited
                st.session_state["comparison_result"]["improved"] = updated_result
                st.success(f"Updated rewrite classification: {updated_result['prediction']}")
            except Exception as exc:
                st.error(f"Re-evaluation failed: {exc}")
        st.caption(
            "The rewrite is produced by a local rule-based template, not a generative-AI service. "
            "A changed category is a model estimate and does not prove that an AI response will be better."
        )


# ---------------------------------------------------------------------
# BATCH ANALYSIS
# ---------------------------------------------------------------------
elif page == "Batch Analysis":
    st.markdown("## Batch Prompt Analysis")
    st.markdown("Upload a CSV file containing prompt text and optionally a domain column to classify multiple prompts.")
    if model_error or build_features is None:
        st.error(model_error or PREPROCESSING_IMPORT_ERROR)
        st.stop()

    uploaded = st.file_uploader("Upload CSV", type=["csv"], key="batch_csv")
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            st.write("Preview")
            st.dataframe(batch_df.head(8), use_container_width=True, hide_index=True)
            prompt_col = st.selectbox("Select the prompt-text column", batch_df.columns.tolist())
            domain_options = ["Use one domain for all rows"] + batch_df.columns.tolist()
            domain_choice = st.selectbox("Domain column (optional)", domain_options)
            default_domain = st.selectbox(
                "Default domain / domain for all rows",
                list(DOMAINS.keys()),
                format_func=lambda x: f"{DOMAINS[x][0]} ({x})",
                key="batch_default_domain",
            )
            if st.button("Analyse all prompts", type="primary", use_container_width=True):
                outputs = []
                progress = st.progress(0)
                total_rows = len(batch_df)
                for index, row in batch_df.iterrows():
                    prompt_value = "" if pd.isna(row[prompt_col]) else str(row[prompt_col]).strip()
                    if not prompt_value:
                        outputs.append({
                            "prompt": prompt_value, "domain": "",
                            "predicted_category": "Skipped",
                            "status": "Empty prompt",
                        })
                    else:
                        row_domain = default_domain
                        if domain_choice != "Use one domain for all rows":
                            candidate = str(row[domain_choice]).strip().upper()
                            if candidate in DOMAINS:
                                row_domain = candidate
                        try:
                            item = predict_prompt(prompt_value, row_domain)
                            output = {
                                "prompt": prompt_value,
                                "domain": row_domain,
                                "predicted_category": item["prediction"],
                                "status": "Analysed",
                            }
                            if item.get("probabilities"):
                                for class_name, probability in item["probabilities"].items():
                                    output[f"probability_{class_name}"] = round(probability, 4)
                            outputs.append(output)
                        except Exception as row_error:
                            outputs.append({
                                "prompt": prompt_value, "domain": row_domain,
                                "predicted_category": "Error",
                                "status": str(row_error),
                            })
                    progress.progress((index + 1) / max(total_rows, 1))
                results_df = pd.DataFrame(outputs)
                st.session_state["batch_results"] = results_df
                st.success(f"Batch analysis finished: {len(results_df)} rows processed.")
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

    batch_results = st.session_state.get("batch_results")
    if batch_results is not None:
        st.markdown("### Batch results")
        st.dataframe(batch_results, use_container_width=True, hide_index=True)
        st.download_button(
            "Download batch results (CSV)",
            data=batch_results.to_csv(index=False).encode("utf-8"),
            file_name="prompt_iq_batch_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if "predicted_category" in batch_results:
            counts = batch_results["predicted_category"].value_counts()
            st.bar_chart(counts)


# ---------------------------------------------------------------------
# PROMPT HISTORY
# ---------------------------------------------------------------------
elif page == "Prompt History":
    st.markdown("## Prompt History")
    st.markdown("Analyses completed during the current browser session.")
    history = st.session_state.get("prompt_history", [])
    if not history:
        st.info("No prompt history yet. Analyse a prompt in Prompt Analyzer first.")
    else:
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download prompt history (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="prompt_iq_history.csv",
            mime="text/csv",
        )
        if st.button("Clear session history"):
            st.session_state["prompt_history"] = []
            st.rerun()


# ---------------------------------------------------------------------
# EXPLAIN MY RESULT
# ---------------------------------------------------------------------
elif page == "Explain My Result":
    st.markdown("## Explain My Result")
    st.markdown("Explore the prompt characteristics extracted for the most recent analysis.")
    result = st.session_state.get("last_analysis")

    if not result:
        st.info("No prompt has been analysed in this session yet. Go to **Prompt Analyzer** and analyse a prompt first.")
    else:
        st.markdown(f"**Predicted category:** `{result['prediction']}`  ·  **Domain:** `{DOMAINS[result['domain']][0]}`")
        with st.expander("View the analysed prompt", expanded=True):
            st.write(result["prompt"])

        values = result["features"]
        word_count = int(values.get("word_count", 0))
        sentence_count = int(values.get("sentence_count", 0))
        cue_total = int(values.get("cue_total", 0))
        m1, m2, m3 = st.columns(3)
        with m1: show_metric("Word count", f"{word_count}", "Words detected")
        with m2: show_metric("Sentence count", f"{sentence_count}", "Sentences detected")
        with m3: show_metric("Cue groups touched", f"{cue_total}/11", "Distinct cue groups detected")

        st.markdown("### Extracted model features")
        feature_df = pd.DataFrame(
            [{"Feature": k, "Value": round(float(v), 4), "Meaning": FEATURE_EXPLANATIONS.get(k, "Numeric text or domain feature used by the trained classifier.")} for k, v in values.items()]
        )
        st.dataframe(feature_df, use_container_width=True, hide_index=True)

        st.markdown("### Model probability estimates")
        if result["probabilities"]:
            p_df = pd.DataFrame(
                [{"Category": k, "Probability": v} for k, v in result["probabilities"].items()]
            ).sort_values("Probability", ascending=False)
            st.bar_chart(p_df.set_index("Category"), horizontal=True)
        else:
            st.caption("The saved model does not expose class probabilities.")

        report_html = make_html_report(result)
        st.download_button(
            "Download analysis report (HTML)",
            data=report_html,
            file_name="prompt_iq_analysis_report.html",
            mime="text/html",
            use_container_width=True,
        )

        st.markdown("### How to interpret this explanation")
        st.write(
            "The values above are measurable characteristics extracted from the prompt. "
            "They help describe what the model received as input. They are not individual PELS criterion scores. "
            "The trained classifier combines the selected features to make its category prediction."
        )
        st.warning(
            "Important: the six criterion scores, final score and human-written justification from the labelled dataset "
            "are not supplied as prediction inputs. This avoids giving the model the answer it is supposed to predict."
        )


# ---------------------------------------------------------------------
# PELS FRAMEWORK
# ---------------------------------------------------------------------
elif page == "PELS Framework":
    st.markdown("## The PELS Evaluation Framework")
    st.markdown(
        "PELS stands for **Prompt Engineering Literacy Scale**. In this project, prompt quality is described through "
        "six complementary criteria. The dataset contains criterion ratings which contribute to the final labelled score."
    )

    st.markdown("### Six criteria at a glance")
    for code, title, question, explanation, example in CRITERIA:
        with st.expander(f"{code} · {title}", expanded=False):
            st.markdown(f"**Guiding question:** {question}")
            st.write(explanation)
            st.markdown("**Example prompt instruction**")
            st.code(example, language="text")

    st.markdown("### Final score calculation")
    st.markdown("The dataset's final score is calculated using a weighted combination of the six criterion scores:")
    st.latex(r"Final = 0.15C_1 + 0.20C_2 + 0.20C_3 + 0.20C_4 + 0.15C_5 + 0.10C_6")
    weights = pd.DataFrame({
        "Criterion": ["C1 Foundations", "C2 Design", "C3 Output Specification", "C4 Domain", "C5 Ethics", "C6 Metacognition"],
        "Weight": [15, 20, 20, 20, 15, 10],
    })
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.barh(weights["Criterion"], weights["Weight"], color="#6B91DA", height=.58)
    ax.invert_yaxis()
    ax.set_xlabel("Contribution to final score (%)", color="#64728A")
    ax.set_xlim(0, 22)
    chart_style(ax, "Criterion weighting")
    for i, v in enumerate(weights["Weight"]):
        ax.text(v + .3, i, f"{v}%", va="center", color="#35445D", fontsize=9, fontweight="bold")
    show_chart(fig)

    st.markdown("### Quality categories")
    bands = st.columns(3)
    with bands[0]:
        st.markdown('<div class="info-card"><span class="pill" style="background:#FCECEC;color:#B83E3E">LOW</span><h4 style="margin-top:12px">Below 4</h4><p>Final score is less than 4.</p></div>', unsafe_allow_html=True)
    with bands[1]:
        st.markdown('<div class="info-card"><span class="pill" style="background:#FFF4E3;color:#A86B14">MID</span><h4 style="margin-top:12px">4 to below 8</h4><p>Final score is at least 4 and less than 8.</p></div>', unsafe_allow_html=True)
    with bands[2]:
        st.markdown('<div class="info-card"><span class="pill" style="background:#E7F6EE;color:#247A50">HIGH</span><h4 style="margin-top:12px">8 to 10</h4><p>Final score is 8 or higher.</p></div>', unsafe_allow_html=True)

    st.caption("The criterion ratings and weighted final score are used to create the dataset labels. They are not used as input features during prediction.")


# ---------------------------------------------------------------------
# DATASET EXPLORER
# ---------------------------------------------------------------------
elif page == "Dataset Explorer":
    st.markdown("## Dataset Explorer")
    st.markdown("Understand the PELS dataset used in the Prompt IQ data-science workflow.")

    if df is None:
        st.error(f"Cleaned dataset not found at: {DATASET_PATH}")
        st.stop()

    required = {"prompt_text", "domain", "quality_band"}
    if not required.issubset(df.columns):
        st.error(f"Dataset is missing required columns: {', '.join(sorted(required - set(df.columns)))}")
        st.stop()

    total = len(df)
    d_count = df["domain"].nunique()
    missing = int(df.isna().sum().sum())
    repeated_prompts = int(df["prompt_text"].duplicated().sum())
    d1, d2, d3, d4 = st.columns(4)
    with d1: show_metric("Cleaned records", f"{total:,}", "Rows available for analysis")
    with d2: show_metric("Prompt domains", str(d_count), "Distinct domains")
    with d3: show_metric("Missing values", f"{missing:,}", "In the cleaned file")
    with d4: show_metric("Repeated prompt texts", f"{repeated_prompts:,}", "In the cleaned file")

    st.markdown("### What does each record contain?")
    st.write(
        "Each row represents one prompt. The dataset stores the prompt text, its domain, "
        "six PELS criterion ratings, a weighted final score, a written justification and a quality band."
    )
    columns_info = pd.DataFrame([
        ("prompt_text", "The actual user-written prompt."),
        ("domain", "One of the five prompt domains."),
        ("C1–C6", "Ratings for the six PELS criteria."),
        ("final_score", "Weighted score calculated from the six criteria."),
        ("justification", "Human-readable explanation associated with the ratings."),
        ("quality_band", "Low, Mid or High label used for classification."),
    ], columns=["Dataset field", "Description"])
    st.dataframe(columns_info, use_container_width=True, hide_index=True)

    st.markdown("### Prompt distribution across domains")
    domain_counts = df["domain"].astype(str).str.upper().value_counts().reindex(list(DOMAINS.keys()), fill_value=0)
    chart_cols = st.columns([1.3, 1])
    with chart_cols[0]:
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar([DOMAINS[x][0] for x in domain_counts.index], domain_counts.values, color="#6B91DA", width=.62)
        chart_style(ax, "Number of prompts by domain")
        ax.tick_params(axis="x", rotation=15)
        for bar, val in zip(bars, domain_counts.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(domain_counts.values)*.015, f"{val:,}", ha="center", fontsize=9, color="#34445D")
        ax.set_ylim(0, max(domain_counts.values)*1.16)
        show_chart(fig)
    with chart_cols[1]:
        st.markdown("#### Domain descriptions")
        for key, (label, desc) in DOMAINS.items():
            st.markdown(f"**{label}** · {int(domain_counts.get(key, 0)):,}")
            st.caption(desc)

    st.markdown("### Quality-band distribution")
    band_order = ["Low", "Mid", "High"]
    band_counts = df["quality_band"].astype(str).str.title().value_counts().reindex(band_order, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    bars = ax.bar(band_counts.index, band_counts.values, color=["#D97979", "#E5B65D", "#65AE8B"], width=.55)
    chart_style(ax, "Cleaned prompts by quality category")
    for bar, val in zip(bars, band_counts.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(band_counts.values)*.015, f"{val:,}", ha="center", fontsize=9, color="#34445D")
    ax.set_ylim(0, max(band_counts.values)*1.16 if max(band_counts.values) else 1)
    show_chart(fig)

    st.markdown("### Explore prompt records")
    selected_domain = st.selectbox("Filter by domain", ["All domains"] + list(DOMAINS.keys()), format_func=lambda x: "All domains" if x == "All domains" else DOMAINS[x][0])
    filtered = df if selected_domain == "All domains" else df[df["domain"].astype(str).str.upper() == selected_domain]
    display_cols = [c for c in ["domain", "quality_band", "final_score", "prompt_text"] if c in filtered.columns]
    st.dataframe(filtered[display_cols].head(100), use_container_width=True, hide_index=True)
    st.caption(f"Showing up to 100 of {len(filtered):,} matching records.")

    with st.expander("Data cleaning explained"):
        st.markdown("""
        **The cleaning workflow used in this project:**
        1. Standardise column names so they are consistent and easier to process.
        2. Remove extra spaces and normalise prompt text and domain labels.
        3. Convert criterion ratings and final scores into numeric values.
        4. Check for missing values and remove records missing required fields.
        5. Check exact duplicate rows and repeated prompt texts.
        6. Validate that criterion and final scores fall within the permitted 1–10 range.
        7. Assign Low, Mid or High labels using the defined score thresholds.
        """)
        st.info("The project cleaning notebook reported 1,674 original records and 1,665 records after removing 9 repeated prompt texts. The table above is calculated directly from the cleaned CSV currently loaded by this application.")


# ---------------------------------------------------------------------
# MODEL INSIGHTS
# ---------------------------------------------------------------------
elif page == "Model Insights":
    st.markdown("## Model Insights")
    st.markdown("A transparent view of the machine-learning workflow and the reported evaluation results.")

    if model_error:
        st.warning(f"Model file unavailable: {model_error}")
    else:
        st.markdown(f"**Loaded model:** {model_name}")
    st.markdown("### Training workflow")
    steps = [
        ("Dataset", "Cleaned PELS prompts with Low, Mid and High labels."),
        ("Feature engineering", "Prompt text converted into numerical features and domain indicators."),
        ("Feature selection", "20 selected features retained for model training and inference."),
        ("Data split", "Stratified 80:20 train/test split: 1,332 training and 333 testing records."),
        ("Model selection", "Baseline, Logistic Regression, Decision Tree, Random Forest and Gradient Boosting were compared."),
        ("Final classifier", "Tuned Random Forest classifier selected for the final application."),
    ]
    for i, (heading, detail) in enumerate(steps, start=1):
        st.markdown(f"**{i:02d} · {heading}**  \n{detail}")

    st.markdown("### Reported test performance")
    accuracy = metric_value(metrics, "overall", "accuracy", 0.8889)
    f1 = metric_value(metrics, "overall", "f1_macro", 0.8895)
    precision = metric_value(metrics, "overall", "precision_macro", 0.8822)
    recall = metric_value(metrics, "overall", "recall_macro", 0.8998)
    roc = metric_value(metrics, "overall", "roc_auc_macro_ovr", 0.9682)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1: show_metric("Accuracy", fmt_pct(accuracy), "Correct test predictions")
    with k2: show_metric("Macro F1", fmt_pct(f1), "Equal class weighting")
    with k3: show_metric("Macro precision", fmt_pct(precision), "Across three classes")
    with k4: show_metric("Macro recall", fmt_pct(recall), "Across three classes")
    with k5: show_metric("Macro ROC-AUC", fmt_pct(roc), "One-vs-rest")

    st.markdown("### Cross-validation and model comparison")
    cv_f1 = metric_value(metrics, "cross_validation", "cv_f1_macro_mean", 0.9141)
    cv_acc = metric_value(metrics, "cross_validation", "cv_accuracy_mean", 0.9159)
    q1, q2 = st.columns(2)
    with q1: show_metric("Cross-validation macro F1", fmt_pct(cv_f1), "Mean reported CV result")
    with q2: show_metric("Cross-validation accuracy", fmt_pct(cv_acc), "Mean reported CV result")

    if cv_results is not None and {"model", "cv_f1_macro"}.issubset(cv_results.columns):
        comp = cv_results.sort_values("cv_f1_macro", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.barh(comp["model"], comp["cv_f1_macro"] * 100, color="#7799D8")
        chart_style(ax, "Cross-validation macro F1 by candidate model")
        ax.set_xlabel("Macro F1 (%)")
        ax.set_xlim(0, 100)
        for bar, val in zip(bars, comp["cv_f1_macro"] * 100):
            ax.text(val + 1, bar.get_y()+bar.get_height()/2, f"{val:.1f}%", va="center", fontsize=9, color="#34445D")
        show_chart(fig)
        st.caption("The final selected model and the cross-validation comparison are separate reported results. The chart shows the comparison file supplied with the project.")

    st.markdown("### Confusion matrix")
    cm = np.array([[80, 18, 0], [11, 170, 7], [0, 1, 46]])
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), ["Low", "Mid", "High"])
    ax.set_yticks(range(3), ["Low", "Mid", "High"])
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title("Test-set confusion matrix", loc="left", fontsize=12, fontweight="bold", color="#263650", pad=14)
    threshold = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "#1D2B45",
                    fontsize=13, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    show_chart(fig)
    st.caption("Rows represent actual labels and columns represent predicted labels. Class order: Low, Mid, High.")

    st.markdown("### Selected model features")
    if selected_features:
        feature_table = pd.DataFrame({
            "Selected feature": selected_features,
            "Description": [FEATURE_EXPLANATIONS.get(x, "Numeric feature used by the model.") for x in selected_features],
        })
        st.dataframe(feature_table, use_container_width=True, hide_index=True)
    if model is not None and hasattr(model, "feature_importances_"):
        st.markdown("### Global feature importance")
        importance_values = np.asarray(model.feature_importances_, dtype=float)
        model_feature_names = list(selected_features or [])
        if len(model_feature_names) == len(importance_values):
            importance_df = pd.DataFrame({
                "Feature": model_feature_names,
                "Importance": importance_values,
            }).sort_values("Importance", ascending=False).head(15)
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.barh(importance_df["Feature"][::-1], importance_df["Importance"][::-1], color="#7799D8")
            chart_style(ax, "Top 15 global feature importances")
            ax.set_xlabel("Relative importance")
            show_chart(fig)
            st.caption(
                "These are global Random Forest impurity-based importance values. "
                "They describe how the model used features across the fitted trees; "
                "they are not causal effects or explanations for one individual prediction."
            )

    st.warning("The test metrics describe performance on the held-out test set. They are not a guarantee that every new prompt will be classified correctly.")


# ---------------------------------------------------------------------
# ABOUT
# ---------------------------------------------------------------------
elif page == "About Prompt IQ":
    st.markdown("## About Prompt IQ")
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">PROJECT PROFILE</div>
      <div class="hero-title">An explainable approach to prompt quality.</div>
      <div class="hero-copy">
        Prompt IQ demonstrates how data science and supervised machine learning
        can be applied to the structured analysis of prompts used with
        generative artificial intelligence systems.
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Problem statement")
    st.write(
        "Users often write prompts with different levels of clarity, structure, context and constraints. "
        "Without a consistent evaluation approach, it can be difficult to understand the characteristics "
        "that distinguish a more structured prompt from a less structured one."
    )
    st.markdown("### Proposed solution")
    st.write(
        "Prompt IQ uses the PELS-labelled dataset to train a supervised classification model. "
        "It extracts numerical characteristics from a new prompt and predicts one of three quality categories: Low, Mid or High."
    )
    st.markdown("### Technology used")
    tech = st.columns(4)
    for col, name, desc in zip(
        tech,
        ["Python", "Pandas & NumPy", "Scikit-learn", "Streamlit"],
        ["Core programming", "Data handling", "Machine learning", "Interactive interface"],
    ):
        with col:
            st.markdown(f'<div class="info-card"><h4>{name}</h4><p>{desc}</p></div>', unsafe_allow_html=True)

    st.markdown("### Scope and limitations")
    st.markdown("""
    - The system predicts prompt-quality categories based on patterns learned from the PELS dataset.
    - It analyses the prompt text and selected domain, not the answer generated by an AI tool.
    - The model's prediction is an estimate and may be incorrect for prompts unlike those in its training data.
    - The explanatory feature values describe measurable text patterns; they are not a complete human evaluation of every PELS criterion.
    - The Prompt Analyzer includes a template-based prompt-structuring feature for Low and Mid predictions. It does not guarantee improved AI responses.
    """)
    st.markdown("### Project title")
    st.success("Prompt IQ: An Explainable Machine Learning Framework for Intelligent Prompt Quality Assessment")


# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8A95A8;font-size:11px;padding:8px 0">'
    'Prompt IQ · Explainable Machine Learning Framework for Intelligent Prompt Quality Assessment'
    '<br>Academic prototype · Predictions are model estimates, not guarantees</div>',
    unsafe_allow_html=True,
)
