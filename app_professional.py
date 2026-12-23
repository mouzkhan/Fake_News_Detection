"""
Fake News Detection System
Professional UI for Research and Production Use
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
import os
from datetime import datetime
import time

# Page Configuration
st.set_page_config(
    page_title="Fake News Detection AI | Research System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS Styling
st.markdown("""
    <style>
    .main { background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); }
    .header-section {
        background: linear-gradient(135deg, #1a237e 0%, #283593 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    }
    .main-title { font-size: 2.5rem; font-weight: 700; color: #1a237e; }
    .analysis-card { background: white; border-radius: 15px; padding: 2rem; box-shadow: 0 4px 20px rgba(0,0,0,0.08); }
    .analyze-btn { background: linear-gradient(135deg, #1a237e 0%, #283593 100%); color: white; border: none; padding: 15px 40px; font-size: 1.2rem; font-weight: 600; border-radius: 10px; cursor: pointer; transition: all 0.3s ease; }
    .analyze-btn:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(26,35,126,0.4); }
    .result-card { background: white; border-radius: 15px; padding: 2rem; box-shadow: 0 4px 20px rgba(0,0,0,0.08); text-align: center; margin-bottom: 1rem; }
    .result-card.real { border-left: 5px solid #4caf50; }
    .result-card.fake { border-left: 5px solid #f44336; }
    .result-text { font-size: 3rem; font-weight: 800; margin: 1rem 0; letter-spacing: 2px; }
    .result-real { color: #4caf50; background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%); padding: 2rem; border-radius: 15px; }
    .result-fake { color: #f44336; background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%); padding: 2rem; border-radius: 15px; }
    .metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-top: 1.5rem; }
    .metric-card { background: white; border-radius: 10px; padding: 1.5rem; text-align: center; box-shadow: 0 2px 10px rgba(0,0,0,0.05); }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a237e; }
    .metric-label { font-size: 0.9rem; color: #607d8b; margin-top: 0.5rem; }
    .sidebar-header { background: linear-gradient(135deg, #1a237e 0%, #283593 100%); color: white; padding: 1.5rem; border-radius: 10px; }
    .section-header { font-size: 1.5rem; font-weight: 700; color: #1a237e; margin-bottom: 1.5rem; padding-bottom: 0.5rem; border-bottom: 3px solid #1a237e; }
    .model-info { background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%); border-radius: 10px; padding: 1.5rem; margin: 1rem 0; border-left: 4px solid #1a237e; }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD MODEL
# ============================================================================
@st.cache_resource
def load_model():
    """Load the trained model and vectorizer"""
    if os.path.exists("fake_news_model.pkl") and os.path.exists("tfidf_vectorizer.pkl"):
        model = joblib.load("fake_news_model.pkl")
        vectorizer = joblib.load("tfidf_vectorizer.pkl")
        return model, vectorizer
    return None, None

model, vectorizer = load_model()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def preprocess_text(text):
    """Clean and preprocess text for analysis"""
    if pd.isna(text): return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def analyze_news(text):
    """Analyze news text and return prediction"""
    if model is None or vectorizer is None: return None, None
    clean_text = preprocess_text(text)
    text_vec = vectorizer.transform([clean_text])
    prediction = model.predict(text_vec)[0]
    probability = model.predict_proba(text_vec)[0]
    return prediction, probability

# ============================================================================
# HEADER SECTION
# ============================================================================
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown("""
        <div class="header-section">
            <h1 style="color: white; margin: 0;">Fake News Detection AI</h1>
            <p style="color: #e1e8ef; margin: 10px 0 0 0; font-size: 1.2rem;">
                Advanced Machine Learning System for Misinformation Detection
            </p>
            <div style="margin-top: 15px; display: flex; gap: 20px; align-items: center;">
                <div style="background: rgba(255,255,255,0.15); padding: 8px 16px; border-radius: 8px;">
                    <span style="font-size: 0.9rem;">Accuracy</span>
                    <div style="font-size: 1.5rem; font-weight: 700;">92.53%</div>
                </div>
                <div style="background: rgba(255,255,255,0.15); padding: 8px 16px; border-radius: 8px;">
                    <span style="font-size: 0.9rem;">Model</span>
                    <div style="font-size: 1.5rem; font-weight: 700;">Logistic Regression</div>
                </div>
                <div style="background: rgba(255,255,255,0.15); padding: 8px 16px; border-radius: 8px;">
                    <span style="font-size: 0.9rem;">Dataset</span>
                    <div style="font-size: 1.5rem; font-weight: 700;">88K+ Samples</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

# ============================================================================
# MODEL INFORMATION
# ============================================================================
st.markdown("<div class='model-info'>", unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("Model Type", "Logistic Regression", "Industry Standard")
with col2: st.metric("Features", "15,000+", "TF-IDF + Bigrams")
with col3: st.metric("Training Data", "88,531", "Articles")
with col4: st.metric("Validation", "5-Fold CV", "Robust")
st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# INPUT SECTION
# ============================================================================
st.markdown("---")
st.markdown("<h2 class='section-header'>Analyze News Content</h2>", unsafe_allow_html=True)

input_card = st.container()
with input_card:
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_input = st.text_area(
            "Paste news article here:",
            height=200,
            placeholder="Enter a complete news article (2-3 sentences minimum)...",
            label_visibility="collapsed"
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Analyze News", use_container_width=True, type="primary"):
            if user_input.strip():
                st.session_state.analyze = True
                st.session_state.input_text = user_input
            else:
                st.warning("Please enter a news article to analyze.")

# ============================================================================
# ANALYSIS RESULTS
# ============================================================================
if st.session_state.get('analyze', False) and 'input_text' in st.session_state:
    input_text = st.session_state.input_text
    
    with st.spinner("Analyzing news content..."):
        time.sleep(0.5)
        prediction, probability = analyze_news(input_text)
    
    if prediction is not None:
        is_real = prediction == 1
        real_conf = probability[1] * 100
        fake_conf = probability[0] * 100
        
        # Describe the model's predicted-class probability; this is not a calibrated
        # or independently verified correctness confidence.
        confidence = real_conf if is_real else fake_conf
        if confidence >= 90: conf_level, conf_color = "Very High", "#4caf50"
        elif confidence >= 75: conf_level, conf_color = "High", "#8bc34a"
        elif confidence >= 60: conf_level, conf_color = "Moderate", "#ff9800"
        else: conf_level, conf_color = "Low", "#f44336"
        
        st.markdown("---")
        st.markdown("<h2 class='section-header'>Analysis Results</h2>", unsafe_allow_html=True)
        
        # Main Result Card
        if is_real:
            st.markdown(f"""
                <div class="result-card real">
                    <div style="color: #607d8b; font-size: 0.9rem; margin-bottom: 0.5rem;">
                        Analysis Complete - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    </div>
                    <div class="result-text result-real">REAL NEWS</div>
                    <div style="color: #607d8b; font-size: 1.1rem; margin-bottom: 1rem;">
                        Predicted-class probability: {confidence:.1f}% ({conf_level})
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="result-card fake">
                    <div style="color: #607d8b; font-size: 0.9rem; margin-bottom: 0.5rem;">
                        Analysis Complete - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    </div>
                    <div class="result-text result-fake">FAKE NEWS</div>
                    <div style="color: #607d8b; font-size: 1.1rem; margin-bottom: 1rem;">
                        Predicted-class probability: {confidence:.1f}% ({conf_level})
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        # Confidence Gauge
        st.markdown("<div class='analysis-card'>", unsafe_allow_html=True)
        st.markdown("<h3>Predicted-class Probability</h3>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<h4 style='text-align: center; color: #4caf50;'>REAL NEWS Probability</h4>", unsafe_allow_html=True)
            st.metric("", f"{real_conf:.1f}%", delta="model probability", label_visibility="collapsed")
            st.progress(real_conf / 100)
        with col2:
            st.markdown("<h4 style='text-align: center; color: #f44336;'>FAKE NEWS Probability</h4>", unsafe_allow_html=True)
            st.metric("", f"{fake_conf:.1f}%", delta="model probability", label_visibility="collapsed")
            st.progress(fake_conf / 100)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Detailed Metrics
        st.markdown("---")
        st.markdown("<h2 class='section-header'>Detailed Metrics</h2>", unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.markdown("<div class='metric-card'><div class='metric-value' style='color: #1a237e;'>92.53%</div><div class='metric-label'>Test Accuracy</div></div>", unsafe_allow_html=True)
        with col2: st.markdown("<div class='metric-card'><div class='metric-value' style='color: #1a237e;'>90.83%</div><div class='metric-label'>Precision (Real)</div></div>", unsafe_allow_html=True)
        with col3: st.markdown("<div class='metric-card'><div class='metric-value' style='color: #1a237e;'>94.60%</div><div class='metric-label'>Recall (Real)</div></div>", unsafe_allow_html=True)
        with col4: st.markdown("<div class='metric-card'><div class='metric-value' style='color: #1a237e;'>92.68%</div><div class='metric-label'>F1-Score (Real)</div></div>", unsafe_allow_html=True)
        
        # Prediction Details
        st.markdown("---")
        st.markdown("<h2 class='section-header'>Prediction Details</h2>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='analysis-card'><h3>Input Analysis</h3><div style='margin-top: 1rem;'><div style='font-size: 0.9rem; color: #607d8b; margin-bottom: 0.5rem;'>Input Text:</div><div style='font-size: 1rem; color: #333; background: #f5f5f5; padding: 1rem; border-radius: 8px;'>" + input_text[:500] + ("..." if len(input_text) > 500 else "") + "</div></div></div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='analysis-card'><h3>Model Statistics</h3><div style='margin-top: 1rem; line-height: 2;'><div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'><span>Model Type:</span><span style='font-weight: 600;'>Logistic Regression</span></div><div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'><span>Features:</span><span style='font-weight: 600;'>15,000+</span></div><div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'><span>N-grams:</span><span style='font-weight: 600;'>1-2</span></div><div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'><span>Training Data:</span><span style='font-weight: 600;'>88,531 samples</span></div></div></div>", unsafe_allow_html=True)
        
        st.session_state.analyze = False

# ============================================================================
# DEMO SECTION
# ============================================================================
st.markdown("---")
st.markdown("<h2 class='section-header'>Demo Examples</h2>", unsafe_allow_html=True)

demo_tabs = st.tabs(["Real News Examples", "Fake News Examples"])

demo_real = [
    {"title": "NASA Rover Mission", "text": "NASA successfully landed the Perseverance rover on Mars on February 18, 2021. The rover is currently exploring the Jezero Crater, searching for signs of ancient microbial life. Scientists at the Jet Propulsion Laboratory are analyzing the high-resolution images and geological samples collected by the rover's instruments."},
    {"title": "UN Sustainable Energy", "text": "The United Nations General Assembly adopted a resolution declaring 2026 as the International Year of Sustainable Energy for All. The resolution emphasizes the importance of renewable energy in combating climate change and promoting global development. Member states have committed to increasing investment in clean energy infrastructure."},
    {"title": "WHO Pandemic Guidelines", "text": "The World Health Organization announced new guidelines for pandemic preparedness. The guidelines include enhanced surveillance systems, rapid response teams, and international cooperation frameworks. Member countries have committed to implementing the measures by 2025."}
]

demo_fake = [
    {"title": "Dragon City Discovery", "text": "Scientists have discovered a hidden city of dragons under the Sahara desert that breathe fire at night. Local villagers report seeing giant winged creatures emerging from underground tunnels during full moon nights. The government has allegedly covered up the discovery for months to prevent public panic."},
    {"title": "Time Travel Technology", "text": "Time travel is now possible using smartphones according to a leaked tech report. Researchers claim to have developed a quantum processor that can manipulate time at the subatomic level. The technology could allow users to 'rewind' and 'fast-forward' through their daily lives."},
    {"title": "Alien Government Takeover", "text": "Aliens have secretly taken over the White House and are controlling global politics from behind the scenes. Government insiders reveal that extraterrestrial beings arrived on Earth decades ago and have been influencing world leaders through mind control technology. The truth has been concealed from the public through a massive media blackout."}
]

with demo_tabs[0]:
    col1, col2, col3 = st.columns(3)
    for i, demo in enumerate(demo_real):
        with col1 if i == 0 else col2 if i == 1 else col3:
            with st.expander(demo["title"], expanded=False):
                st.info(demo["text"])
                if st.button("Test Example", key=f"real_demo_{i}"):
                    st.session_state.input_text = demo["text"]
                    st.session_state.analyze = True
                    st.rerun()

with demo_tabs[1]:
    col1, col2, col3 = st.columns(3)
    for i, demo in enumerate(demo_fake):
        with col1 if i == 0 else col2 if i == 1 else col3:
            with st.expander(demo["title"], expanded=False):
                st.error(demo["text"])
                if st.button("Test Example", key=f"fake_demo_{i}"):
                    st.session_state.input_text = demo["text"]
                    st.session_state.analyze = True
                    st.rerun()

# ============================================================================
# MODEL PERFORMANCE METRICS
# ============================================================================
st.markdown("---")
st.markdown("<h2 class='section-header'>Model Performance</h2>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("<div class='analysis-card'><h3>Accuracy Metrics</h3><div style='margin-top: 1.5rem;'>", unsafe_allow_html=True)
    for label, value, color in [("Accuracy", 92.53, "#1a237e"), ("Precision (Real)", 90.83, "#1a237e"), ("Recall (Real)", 94.60, "#1a237e"), ("F1-Score (Real)", 92.68, "#1a237e")]:
        st.markdown(f"""
            <div style="margin-bottom: 1rem;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;"><span>{label}</span><span style="font-weight: 700;">{value:.2f}%</span></div>
                <div style="background: #e0e0e0; height: 8px; border-radius: 4px;"><div style="background: {color}; width: {value}%; height: 100%; border-radius: 4px;"></div></div>
            </div>
        """, unsafe_allow_html=True)
    st.markdown("</div></div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='analysis-card'><h3>Confusion Matrix</h3><div style='margin-top: 1rem; overflow-x: auto;'><table style='width: 100%; border-collapse: collapse;'><thead><tr style='background: #f5f5f5;'><th style='padding: 1rem; text-align: center;'>Actual\\Pred</th><th style='padding: 1rem; text-align: center;'>Fake</th><th style='padding: 1rem; text-align: center;'>True</th></tr></thead><tbody><tr><td style='padding: 1rem; font-weight: 600; background: #f5f5f5;'>Fake</td><td style='padding: 1rem; text-align: center; border-right: 2px solid #e0e0e0; border-bottom: 2px solid #e0e0e0;'>1,809</td><td style='padding: 1rem; text-align: center; border-bottom: 2px solid #e0e0e0;'>191</td></tr><tr><td style='padding: 1rem; font-weight: 600; background: #f5f5f5;'>True</td><td style='padding: 1rem; text-align: center; border-right: 2px solid #e0e0e0;'>108</td><td style='padding: 1rem; text-align: center;'>1,892</td></tr></tbody></table></div><div style='margin-top: 1.5rem;'>", unsafe_allow_html=True)
    for label, value, color in [("True Positives (Fake)", 1809, "#4caf50"), ("True Negatives (True)", 1892, "#4caf50"), ("False Positives", 191, "#f44336"), ("False Negatives", 108, "#f44336")]:
        st.markdown(f"<div style='display: flex; justify-content: space-between; padding: 0.5rem 0; border-bottom: 1px solid #e0e0e0;'><span>{label}</span><span style='font-weight: 600; color: {color};'>{value:,}</span></div>", unsafe_allow_html=True)
    st.markdown("</div></div>", unsafe_allow_html=True)

# ============================================================================
# USAGE GUIDANCE
# ============================================================================
st.markdown("---")
st.markdown("<h2 class='section-header'>How to Use</h2>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("<div class='analysis-card'><h3>DO - Good Inputs</h3><div style='margin-top: 1rem;'>", unsafe_allow_html=True)
    for title, text in [("Real News - NASA", "NASA successfully landed the Perseverance rover on Mars. The rover is exploring Jezero Crater, searching for signs of ancient microbial life. Scientists are analyzing the high-resolution images and geological samples."), ("Real News - UN", "The World Health Organization announced new guidelines for pandemic preparedness. The guidelines include enhanced surveillance systems, rapid response teams, and international cooperation frameworks.")]:
        st.markdown(f"<div style='background: #e8f5e9; padding: 1rem; border-radius: 8px; margin-bottom: 1rem; border-left: 4px solid #4caf50;'><strong>{title}:</strong><br>{text}</div>", unsafe_allow_html=True)
    st.markdown("</div></div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='analysis-card'><h3>DON'T - Avoid These</h3><div style='margin-top: 1rem;'>", unsafe_allow_html=True)
    for title, text in [("Too Short", "Donald Trump is president of USA"), ("Single Sentence", "NASA landed rover on Mars"), ("Question", "Is Donald Trump the president?")]:
        st.markdown(f"<div style='background: #ffebee; padding: 1rem; border-radius: 8px; margin-bottom: 1rem; border-left: 4px solid #f44336;'><strong>{title}:</strong><br>{text}</div>", unsafe_allow_html=True)
    st.markdown("<div style='margin-top: 1rem; padding: 1rem; background: #fff3e0; border-radius: 8px;'><strong>Tip:</strong> Use full news articles with 2-3+ sentences for best results.</div>", unsafe_allow_html=True)
    st.markdown("</div></div>", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("<div class='sidebar-header'><h2 style='margin: 0;'>Fake News AI</h2><p style='margin: 10px 0 0 0; font-size: 0.9rem; opacity: 0.9;'>Research-Grade Misinformation Detection System</p></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.subheader("Dataset Statistics")
    try:
        fake = pd.read_csv("Fake_github.csv.gz")
        true = pd.read_csv("True_github.csv.gz")
        total = len(fake) + len(true)
        st.write(f"Total Articles: {total:,}")
        st.write(f"Fake: {len(fake):,} ({len(fake)/total*100:.1f}%)")
        st.write(f"True: {len(true):,} ({len(true)/total*100:.1f}%)")
    except: st.write("Loading...")
    st.markdown("---")
    st.subheader("Model Configuration")
    st.write("Algorithm: Logistic Regression")
    st.write("Features: TF-IDF (15,000+)")
    st.write("N-grams: Unigrams & Bigrams (1-2)")
    st.write("Stopwords: English")
    st.markdown("---")
    st.subheader("Performance")
    st.write("Accuracy: 92.53%")
    st.write("Precision (Real): 90.83%")
    st.write("Recall (Real): 94.60%")
    st.write("F1-Score (Real): 92.68%")
    st.write("5-fold CV: 92.79% +/- 0.44%")
    st.markdown("---")
    st.markdown("### How It Works")
    st.markdown("1. Input: News article text")
    st.markdown("2. Preprocess: Clean and vectorize")
    st.markdown("3. Analyze: ML model predicts")
    st.markdown("4. Result: Real or Fake with model probability")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("<div style='text-align: center; color: #607d8b; padding: 2rem;'>Fake News Detection AI | Advanced Machine Learning for Misinformation Detection | Research Grade System</div>", unsafe_allow_html=True)
