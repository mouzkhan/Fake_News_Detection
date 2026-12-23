import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
import joblib
import os
from datetime import datetime

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Configure page
st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.markdown("""
    <style>
    .reportview-container {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .stButton>button {
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: bold;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
    }
    .real {
        background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        color: white;
    }
    .fake {
        background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("📊 Fake News Detection AI")
    st.markdown("---")
    
    st.subheader("About")
    st.info("""
    This application uses machine learning to detect fake news.
    
    **Model**: Logistic Regression (TF-IDF)
    
    **Test accuracy**: 92.53%

    **Evaluation sample**: 20,000 articles
    """)
    
    st.markdown("---")
    
    st.subheader("How it works:")
    st.markdown("""
    1. **Input**: Enter news text
    2. **Preprocessing**: Clean and vectorize text
    3. **Prediction**: ML model predicts real/fake
    4. **Probability**: Logistic Regression output is shown
    """)
    
    st.markdown("---")
    
    st.markdown("### 📈 Quick Stats")
    
    # Load and display some stats
    try:
        fake = pd.read_csv("Fake_github.csv.gz")
        true = pd.read_csv("True_github.csv.gz")
        
        st.write(f"**Total Articles**: {len(fake) + len(true):,}")
        st.write(f"**Fake Articles**: {len(fake):,}")
        st.write(f"**True Articles**: {len(true):,}")
        
        # Calculate text statistics
        all_text = pd.concat([fake['text'], true['text']])
        avg_length = all_text.apply(lambda x: len(str(x))).mean()
        st.write(f"**Avg. Text Length**: {avg_length:.0f} chars")
        
    except:
        st.write("Statistics loading...")
    
    st.markdown("---")
    
    st.markdown("### 🔍 Features")
    st.markdown("""
    ✓ TF-IDF Vectorization
    ✓ Lemmatization
    ✓ N-Grams (1-2)
    ✓ Cross-Validation
    """)

# ============================================================================
# MAIN CONTENT
# ============================================================================
st.title("📰 Fake News Detection System")
st.markdown("### AI-Powered Fake News Detection for Research and Education")
st.markdown("---")

# Initialize session state
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None
if 'model' not in st.session_state:
    st.session_state.model = None

# ============================================================================
# LOAD MODEL
# ============================================================================
def load_model():
    """Load or train model"""
    if st.session_state.model is None or st.session_state.vectorizer is None:
        if os.path.exists("fake_news_model.pkl") and os.path.exists("tfidf_vectorizer.pkl"):
            st.session_state.model = joblib.load("fake_news_model.pkl")
            st.session_state.vectorizer = joblib.load("tfidf_vectorizer.pkl")
            return True
        else:
            # Train if not exists
            with st.spinner("Training model (first time use)..."):
                import subprocess
                result = subprocess.run(['python', 'train_model_enhanced.py'], 
                                      capture_output=True, text=True)
                if result.returncode == 0:
                    st.session_state.model = joblib.load("fake_news_model.pkl")
                    st.session_state.vectorizer = joblib.load("tfidf_vectorizer.pkl")
                    st.success("✅ Model trained successfully!")
                    return True
                else:
                    st.error("❌ Model training failed. Please run train_model_enhanced.py manually.")
                    return False
    return True

# ============================================================================
# PREPROCESSING FUNCTION
# ============================================================================
def preprocess_text(text):
    """Advanced text preprocessing"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s!?.,]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize and lemmatize
    try:
        tokens = word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words]
        text = ' '.join(tokens)
    except:
        pass
    
    return text

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================
def predict_news(text):
    """Predict news authenticity"""
    if not load_model():
        return None, None, None
    
    # Preprocess
    clean_text = preprocess_text(text)
    
    # Vectorize
    text_vec = st.session_state.vectorizer.transform([clean_text])
    
    # Predict
    prediction = st.session_state.model.predict(text_vec)[0]
    probability = st.session_state.model.predict_proba(text_vec)[0]
    
    return prediction, probability, clean_text

# ============================================================================
# UI SECTION 1: INPUT
# ============================================================================
st.subheader("🔍 Analyze News Text")
st.markdown("Enter news text below to check its authenticity")

# Input text area
user_input = st.text_area(
    "Enter news headline or full article:",
    height=150,
    placeholder="Type or paste your news article here..."
)

# Analyze button
col1, col2 = st.columns([1, 3])
with col1:
    analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True)

# ============================================================================
# UI SECTION 2: DEMO EXAMPLES
# ============================================================================
st.markdown("---")
st.subheader("📚 Demo Examples")

demo_cases = {
    "Real News": [
        "NASA successfully landed the Perseverance rover on Mars, sending back high-resolution images of the Martian surface.",
        "The United Nations declared 2026 as the International Year of Sustainable Energy for All.",
        "Donald Trump was inaugurated as the 45th President of the United States on January 20, 2017."
    ],
    "Fake News": [
        "Scientists discovered a hidden city of dragons under the Sahara desert that breathe fire at night.",
        "Time travel is now possible using smartphones according to a leaked tech report.",
        "Aliens have secretly taken over the White House and are controlling global politics."
    ]
}

demo_tabs = st.tabs(["Real News Examples", "Fake News Examples"])

with demo_tabs[0]:
    for i, example in enumerate(demo_cases["Real News"]):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**{i+1}.** {example}")
        with col2:
            if st.button("Test", key=f"real_{i}"):
                st.session_state.temp_input = example

with demo_tabs[1]:
    for i, example in enumerate(demo_cases["Fake News"]):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**{i+1}.** {example}")
        with col2:
            if st.button("Test", key=f"fake_{i}"):
                st.session_state.temp_input = example

# Handle demo button clicks
if 'temp_input' in st.session_state:
    user_input = st.session_state.temp_input
    del st.session_state.temp_input
    analyze_btn = True

# ============================================================================
# PREDICTION RESULTS
# ============================================================================
if analyze_btn and user_input.strip():
    with st.spinner("Analyzing..."):
        prediction, probability, clean_text = predict_news(user_input)
    
    if prediction is not None:
        # Store in history
        result = {
            'text': user_input[:100] + "..." if len(user_input) > 100 else user_input,
            'prediction': prediction,
            'probability': probability,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        st.session_state.prediction_history.append(result)
        
        # Display results
        st.markdown("---")
        st.subheader("📊 Analysis Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Prediction Box
            if prediction == 1:
                st.markdown(
                    '<div class="prediction-box real">✅ REAL NEWS</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="prediction-box fake">❌ FAKE NEWS</div>',
                    unsafe_allow_html=True
                )
        
        with col2:
            # Predicted-class probability
            predicted_probability = max(probability) * 100
            st.metric("Predicted-class Probability", f"{predicted_probability:.2f}%")
            
            # Probability breakdown
            st.write("### Probability Breakdown")
            prob_df = pd.DataFrame({
                'Class': ['Fake', 'Real'],
                'Probability': [probability[0] * 100, probability[1] * 100]
            })
            st.bar_chart(prob_df.set_index('Class'))

# ============================================================================
# HISTORY
# ============================================================================
if st.session_state.prediction_history:
    st.markdown("---")
    st.subheader("📝 Prediction History")
    
    history_df = pd.DataFrame(st.session_state.prediction_history)
    
    for idx, row in history_df.iterrows():
        with st.expander(f"{row['timestamp']} - {'Real' if row['prediction'] == 1 else 'Fake'}"):
            st.write(f"**Input:** {row['text']}")
            st.write(f"**Predicted-class probability:** {max(row['probability']) * 100:.2f}%")

# ============================================================================
# STATISTICS SECTION
# ============================================================================
st.markdown("---")
st.subheader("📈 Model Performance Statistics")

try:
    with open('evaluation_report.txt', 'r') as f:
        report = f.read()
    
    # Extract key metrics
    if 'Accuracy' in report:
        st.info("✅ Evaluation report found! Model has been trained and evaluated.")
        
        # Display key metrics from report
        metrics = report.split('Model Comparison')[0].split('\n')
        for line in metrics[-10:]:
            if line.strip():
                st.text(line)
    
except FileNotFoundError:
    st.warning("⚠️ Run 'python train_model_enhanced.py' first to train the model and generate evaluation report.")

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
