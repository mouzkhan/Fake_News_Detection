"""Responsive Streamlit interface for the fake-news research classifier."""

import re
from pathlib import Path

import joblib
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "fake_news_model.pkl"
VECTORIZER_PATH = PROJECT_DIR / "tfidf_vectorizer.pkl"

st.set_page_config(
    page_title="NewsCheck | Research Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --ink: #142b3b;
        --muted: #526777;
        --brand: #155e75;
        --line: #dce5eb;
        --surface: #ffffff;
    }
    .stApp { background: #f4f7f9; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(244, 247, 249, .92); }
    .block-container { max-width: 1120px; padding: 2rem 1.5rem 3rem; }
    .hero {
        background: linear-gradient(120deg, #12334a, #17647a);
        border-radius: 18px;
        color: #fff;
        padding: clamp(1.5rem, 4vw, 2.6rem);
        margin-bottom: 1.4rem;
    }
    .hero h1 { color: #fff; font-size: clamp(1.8rem, 4vw, 2.6rem); margin: 0 0 .45rem; }
    .hero p { color: #e5f1f5; font-size: 1.05rem; margin: 0; max-width: 720px; }
    .eyebrow {
        color: #b9e4ee;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .11em;
        margin-bottom: .7rem;
        text-transform: uppercase;
    }
    .section-title { color: var(--ink); font-size: 1.35rem; font-weight: 700; margin: 1.4rem 0 .25rem; }
    .section-copy { color: var(--muted); margin: 0 0 1rem; }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        min-height: 105px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stTextArea"] textarea {
        background: #fff;
        border-color: #c7d4dd;
        border-radius: 10px;
        line-height: 1.55;
    }
    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--brand);
        box-shadow: 0 0 0 2px rgba(21, 94, 117, .16);
    }
    .result-panel {
        background: var(--surface);
        border: 1px solid var(--line);
        border-left: 5px solid var(--brand);
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        margin: .5rem 0 1rem;
    }
    .result-panel.real { border-left-color: #16704a; }
    .result-panel.fake { border-left-color: #b54735; }
    .result-label { color: var(--muted); font-size: .85rem; margin-bottom: .25rem; }
    .result-value { color: var(--ink); font-size: clamp(1.4rem, 3vw, 1.9rem); font-weight: 750; }
    [data-testid="stSidebar"] { background: #edf3f6; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #263e4e; }
    button[kind="primary"] { background: var(--brand); border-color: var(--brand); }
    button[kind="primary"]:hover { background: #104b5e; border-color: #104b5e; }
    button:focus-visible { outline: 3px solid #4e9bb0; outline-offset: 2px; }
    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .hero { border-radius: 14px; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .75rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the model artifacts, if both are present."""
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


def preprocess_text(text):
    """Normalize article text using the same cleaning used by the trainer."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def analyze_news(text, model, vectorizer):
    """Return the predicted label and optional class probabilities."""
    clean_text = preprocess_text(text)
    if not clean_text:
        raise ValueError("No English words remained after cleaning the article.")

    text_vector = vectorizer.transform([clean_text])
    prediction = model.predict(text_vector)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        class_probabilities = model.predict_proba(text_vector)[0]
        probabilities = dict(zip(model.classes_, class_probabilities))
    return prediction, probabilities


model, vectorizer = load_model()

st.markdown(
    """
    <header class="hero">
        <div class="eyebrow">Research tool · English-language articles</div>
        <h1>NewsCheck</h1>
        <p>Review text patterns with a machine-learning classifier. Treat every result as a
        research signal—not a fact-check or a verdict on the source.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

metric_columns = st.columns(3)
classifier_name = type(model).__name__ if model is not None else "Unavailable"
if classifier_name == "LogisticRegression":
    classifier_name = "Logistic regression"
for column, label, value in zip(
    metric_columns,
    ("Held-out accuracy", "Evaluation sample", "Classifier"),
    ("92.53%", "20,000 articles", classifier_name),
):
    with column:
        st.metric(label, value)
st.caption(
    "Evaluation: balanced, held-out sample from the project dataset. "
    "Accuracy on new sources or current events may differ."
)

if model is None or vectorizer is None:
    st.error(
        "The trained model files are missing. Place "
        "`fake_news_model.pkl` and `tfidf_vectorizer.pkl` in the project folder, "
        "or train them with `python train_model_fast.py`."
    )

st.markdown('<div class="section-title">Analyze an article</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="section-copy">Paste a headline or article below. Longer text gives the '
    "classifier more language to analyze.</p>",
    unsafe_allow_html=True,
)

st.session_state.setdefault("news_input", "")
if "pending_demo" in st.session_state:
    st.session_state.news_input = st.session_state.pop("pending_demo")

with st.form("news_analysis_form"):
    st.text_area(
        "News text",
        key="news_input",
        height=190,
        placeholder="Paste news text here…",
        help="Text is analyzed by the app server; claims are not independently fact-checked.",
    )
    submitted = st.form_submit_button("Analyze article", type="primary", use_container_width=True)

if submitted:
    submitted_text = st.session_state.news_input.strip()
    if not submitted_text:
        st.session_state.analysis_text = None
        st.warning("Enter some news text before starting an analysis.")
    elif model is not None and vectorizer is not None:
        st.session_state.analysis_text = submitted_text

analysis_text = st.session_state.get("analysis_text")
if analysis_text and model is not None and vectorizer is not None:
    try:
        prediction, probabilities = analyze_news(analysis_text, model, vectorizer)
    except ValueError as error:
        st.warning(str(error))
    else:
        is_real = prediction == 1
        label = "Likely real-news pattern" if is_real else "Likely fake-news pattern"
        style = "real" if is_real else "fake"
        st.markdown(
            f"""
            <div class="result-panel {style}">
                <div class="result-label">Classifier output - not a verified fact-check</div>
                <div class="result-value">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if probabilities is not None and 0 in probabilities and 1 in probabilities:
            real_probability = float(probabilities[1])
            fake_probability = float(probabilities[0])
            probability_columns = st.columns(2)
            with probability_columns[0]:
                st.metric("Model probability · real class", f"{real_probability:.1%}")
                st.progress(real_probability)
            with probability_columns[1]:
                st.metric("Model probability · fake class", f"{fake_probability:.1%}")
                st.progress(fake_probability)
            st.caption(
                "Model probabilities are not calibrated confidence scores and do not "
                "measure whether the article is factually correct."
            )
        else:
            st.info("This model does not provide class probabilities.")
        with st.expander("Article analyzed"):
            st.text(analysis_text[:2000] + ("…" if len(analysis_text) > 2000 else ""))

st.markdown('<div class="section-title">Try an example</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="section-copy">Examples demonstrate classifier behavior; their labels are '
    "illustrative, not independent verification.</p>",
    unsafe_allow_html=True,
)

demo_cases = {
    "Examples labelled real": [
        (
            "NASA rover mission",
            "NASA successfully landed the Perseverance rover on Mars on February 18, 2021. "
            "The rover is exploring Jezero Crater, searching for signs of ancient microbial "
            "life. Scientists are analyzing images and geological samples.",
        ),
        (
            "UN sustainable energy",
            "The United Nations General Assembly adopted a resolution declaring 2026 as "
            "the International Year of Sustainable Energy for All. Member states committed "
            "to increasing investment in clean energy infrastructure.",
        ),
    ],
    "Examples labelled fake": [
        (
            "Dragon city discovery",
            "Scientists have discovered a hidden city of dragons under the Sahara desert "
            "that breathe fire at night. The government has allegedly covered up the "
            "discovery to prevent public panic.",
        ),
        (
            "Time travel technology",
            "Time travel is now possible using smartphones according to a leaked tech "
            "report. Researchers claim to have developed a quantum processor that can "
            "manipulate time at the subatomic level.",
        ),
    ],
}

demo_tabs = st.tabs(list(demo_cases))
for tab, examples in zip(demo_tabs, demo_cases.values()):
    with tab:
        for index, (title, text) in enumerate(examples):
            with st.expander(title):
                st.write(text)
                if st.button("Analyze this example", key=f"demo_{index}_{title}"):
                    st.session_state.pending_demo = text
                    st.session_state.analysis_text = text
                    st.rerun()

with st.sidebar:
    st.title("About NewsCheck")
    st.write(
        "A research demonstration that classifies English news text using TF-IDF "
        "features and a Logistic Regression model."
    )
    if model is not None and vectorizer is not None:
        st.success("Model artifacts loaded")
        st.write(f"Vocabulary features: {len(vectorizer.get_feature_names_out()):,}")
    else:
        st.warning("Model artifacts are not available")
    st.divider()
    st.subheader("Evaluation")
    st.write("Accuracy: 92.53%")
    st.write("Precision (real class): 90.83%")
    st.write("Recall (real class): 94.60%")
    st.write("F1-score (real class): 92.68%")
    st.write("5-fold cross-validation: 92.79% +/- 0.44%")
    st.caption(
        "Metrics are from the 20,000-article evaluation run in `evaluation_report.txt`. "
        "They do not establish performance on other sources, languages, or time periods."
    )

st.markdown('<div class="section-title">Evaluation details</div>', unsafe_allow_html=True)
st.caption("Confusion matrix from the 4,000-article held-out test set.")
st.table(
    {
        "Actual class": ["Fake", "Real"],
        "Predicted fake": [1809, 108],
        "Predicted real": [191, 1892],
    }
)
st.caption(
    "Treating fake as the positive class: 1,809 true positives, 108 false positives, "
    "191 false negatives, and 1,892 true negatives."
)
st.caption(
    "NewsCheck is an educational research tool. Verify claims with reliable, independent "
    "sources before drawing conclusions."
)
