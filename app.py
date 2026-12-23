import streamlit as st
import pandas as pd
import re
import joblib
import os
import nltk

# Download required NLTK data
nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords

st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="📰",
    layout="wide"
)

# ============================================================================
# PAGE HEADER
# ============================================================================
st.title("📰 Fake News Detection System")
st.markdown("### AI-Powered Misinformation Detection")
st.markdown("---")

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("ℹ️ About")
    st.success("This application uses machine learning to detect fake news.")
    
    st.markdown("---")
    
    # Load model info
    if os.path.exists("fake_news_model.pkl"):
        st.success("✅ Model loaded successfully!")
    else:
        st.warning("⚠️ Running first-time training...")
    
    st.markdown("---")
    
    # Show dataset stats
    st.subheader("📊 Dataset Statistics")
    
    try:
        fake = pd.read_csv("Fake_github.csv.gz")
        true = pd.read_csv("True_github.csv.gz")
        total = len(fake) + len(true)
        
        st.write(f"**Total Articles**: {total:,}")
        st.write(f"**Fake Articles**: {len(fake):,} ({len(fake)/total*100:.1f}%)")
        st.write(f"**True Articles**: {len(true):,} ({len(true)/total*100:.1f}%)")
        
    except Exception as e:
        st.write("Dataset stats unavailable")
    
    st.markdown("---")
    
    st.markdown("### 🔧 Model Info")
    st.write("**Algorithm**: Logistic Regression")
    st.write("**Features**: TF-IDF (1-2 grams)")
    st.write("**Stopwords**: English")
    st.write("**Test Accuracy**: 92.53% (20,000-article sample)")

# ============================================================================
# TRAIN MODEL IF NOT EXISTS
# ============================================================================
@st.cache_resource
def get_model():
    """Load or train model"""
    if not os.path.exists("fake_news_model.pkl"):
        with st.spinner("Training model..."):
            # Train using enhanced script
            import subprocess
            import sys
            result = subprocess.run([
                sys.executable, 'train_model.py'
            ], capture_output=True, text=True)
    
    model = joblib.load("fake_news_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

# ============================================================================
# PREPROCESSING FUNCTION
# ============================================================================
def preprocess_text(text):
    """Clean and preprocess text"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================
def predict_news(text):
    """Predict news authenticity"""
    model, vectorizer = get_model()
    
    # Preprocess
    clean_text = preprocess_text(text)
    
    if not clean_text:
        return None, None
    
    # Vectorize
    text_vec = vectorizer.transform([clean_text])
    
    # Predict
    prediction = model.predict(text_vec)[0]
    probability = model.predict_proba(text_vec)[0]
    
    return prediction, probability

# ============================================================================
# INPUT SECTION
# ============================================================================
st.subheader("🔍 Analyze News Text")
st.markdown("Enter a news headline or article below to check its authenticity")

col1, col2 = st.columns([3, 1])

with col1:
    user_input = st.text_area(
        "Enter news text:",
        height=150,
        placeholder="Type or paste your news article here..."
    )

with col2:
    analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True)

# ============================================================================
# PREDICTION & RESULTS
# ============================================================================
if analyze_btn and user_input.strip():
    with st.spinner("Analyzing..."):
        prediction, probability = predict_news(user_input)
    
    if prediction is not None:
        # Create result columns
        col1, col2 = st.columns(2)
        
        with col1:
            # Display Result
            if prediction == 1:
                st.success(
                    '<div style="padding: 30px; border-radius: 10px; '
                    'background: linear-gradient(135deg, #28a745 0%, #20c997 100%); '
                    'color: white; text-align: center; font-size: 28px; font-weight: bold;">'
                    '✅ REAL NEWS'
                    '</div>',
                    unsafe_allow_html=True
                )
                st.info(f"Predicted-class probability: {max(probability) * 100:.2f}%")
            else:
                st.error(
                    '<div style="padding: 30px; border-radius: 10px; '
                    'background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%); '
                    'color: white; text-align: center; font-size: 28px; font-weight: bold;">'
                    '❌ FAKE NEWS'
                    '</div>',
                    unsafe_allow_html=True
                )
                st.warning(f"Predicted-class probability: {max(probability) * 100:.2f}%")
        
        with col2:
            # Probability breakdown
            st.subheader("📊 Probability Breakdown")
            
            prob_df = pd.DataFrame({
                'Class': ['Fake News', 'Real News'],
                'Probability': [probability[0] * 100, probability[1] * 100]
            })
            
            st.bar_chart(prob_df.set_index('Class'), use_container_width=True)
            
            # Detailed metrics
            st.markdown("---")
            st.subheader("📈 Model Metrics")
            st.write("**Evaluation: 20,000-article balanced sample**")
            st.write("**Accuracy**: 92.53%")
            st.write("**Precision (True/Real class)**: 90.83%")
            st.write("**Recall (True/Real class)**: 94.60%")
            st.write("**F1-Score (True/Real class)**: 92.68%")
            st.write("**5-fold CV accuracy**: 92.79% ± 0.44%")

# ============================================================================
# DEMO EXAMPLES
# ============================================================================
st.markdown("---")
st.subheader("📚 Demo Examples")
st.markdown("Try these examples to see the model in action")

demo_tabs = st.tabs(["Real News Examples", "Fake News Examples"])

demo_real = [
    "NASA successfully landed the Perseverance rover on Mars, sending back high-resolution images.",
    "The United Nations declared 2026 as the International Year of Sustainable Energy for All.",
    "Donald Trump was inaugurated as the 45th President of the United States in 2017."
]

demo_fake = [
    "Scientists discovered a hidden city of dragons under the Sahara desert.",
    "Time travel is now possible using smartphones according to a leaked report.",
    "Aliens have secretly taken over the White House and control global politics."
]

with demo_tabs[0]:
    for i, example in enumerate(demo_real):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**{i+1}.** {example}")
        with col2:
            if st.button("Test", key=f"real_{i}"):
                with st.spinner("Analyzing..."):
                    prediction, probability = predict_news(example)
                    if prediction == 1:
                        st.success("✅ Real News")
                    else:
                        st.error("❌ Fake News")

with demo_tabs[1]:
    for i, example in enumerate(demo_fake):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**{i+1}.** {example}")
        with col2:
            if st.button("Test", key=f"fake_{i}"):
                with st.spinner("Analyzing..."):
                    prediction, probability = predict_news(example)
                    if prediction == 0:
                        st.error("❌ Fake News")
                    else:
                        st.success("✅ Real News")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Fake News Detection AI | Powered by Machine Learning | Research Project"
    "</div>",
    unsafe_allow_html=True
)
