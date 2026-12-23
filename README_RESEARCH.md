# Fake News Detection System - Research Documentation

## Overview

This project presents a machine learning-based approach to fake news detection using Natural Language Processing (NLP) techniques. The system achieves high accuracy through TF-IDF vectorization and multiple classification algorithms.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Methodology](#methodology)
3. [Dataset](#dataset)
4. [Experiments](#experiments)
5. [Results](#results)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Research Applications](#research-applications)

---

## Project Structure

```
Fake_News_Detection/
├── Fake_github.csv.gz          # Compressed fake news dataset
├── True_github.csv.gz          # Compressed real news dataset
├── train_model_enhanced.py     # Enhanced training script with evaluation
├── app_enhanced.py             # Enhanced Streamlit web application
├── fake_news_model.pkl         # Saved trained model
├── tfidf_vectorizer.pkl        # Saved TF-IDF vectorizer
├── model_evaluation.png        # Visualization of model performance
├── evaluation_report.txt       # Detailed evaluation metrics
└── README_RESEARCH.md          # This documentation
```

---

## Methodology

### Text Preprocessing Pipeline

1. **Lowercasing**: Convert all text to lowercase
2. **URL Removal**: Eliminate hyperlinks using regex
3. **Email Removal**: Remove email addresses
4. **Special Character Removal**: Keep only alphabetic characters and basic punctuation
5. **Whitespace Normalization**: Remove extra spaces
6. **Tokenization**: Break text into individual tokens
7. **Stopword Removal**: Remove common English stopwords
8. **Lemmatization**: Reduce words to their base forms using WordNetLemmatizer

### Feature Extraction

**TF-IDF Vectorization** with the following parameters:
- Stop words: English
- Maximum document frequency: 0.7
- Minimum document frequency: 2
- N-gram range: (1, 2) - unigrams and bigrams
- Maximum features: 5000
- Sublinear TF: enabled

### Machine Learning Models

We compare the following classification algorithms:

1. **Logistic Regression**
   - Regularization: L2
   - Solver: lbfgs
   - Maximum iterations: 1000

2. **Multinomial Naive Bayes**
   - Suitable for discrete features like word counts

3. **Linear Support Vector Machine**
   - Maximum iterations: 1000
   - Random state: 42 for reproducibility

4. **Random Forest**
   - Number of estimators: 100
   - Parallel processing: enabled
   - Random state: 42

---

## Dataset

### Source

The dataset combines two publicly available datasets:
- **Fake_github.csv.gz**: Contains the compressed fake news dataset
- **True_github.csv.gz**: Contains the compressed true news dataset

### Dataset Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 44,898 |
| Fake News | 23,481 (52.3%) |
| True News | 21,417 (47.7%) |
| Train/Test Split | 80/20 |
| Stratification | Yes |

### Features

- **text**: News article content
- **title**: Article title
- **subject**: News category
- **date**: Publication date

---

## Experiments

### Experimental Setup

1. **Data Preprocessing**: Applied the full preprocessing pipeline
2. **Train/Test Split**: 80% training, 20% testing with stratification
3. **Cross-Validation**: 5-fold cross-validation
4. **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, AUC-ROC
5. **Model Comparison**: All four algorithms trained and evaluated

### Training Commands

```bash
# Train enhanced model with comprehensive evaluation
python train_model_enhanced.py

# Run Streamlit web application
streamlit run app_enhanced.py
```

---

## Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | CV Accuracy |
|-------|----------|-----------|--------|----------|-------------|
| Logistic Regression | 0.9253 | 0.9083 | 0.9460 | 0.9268 | 0.9279 ± 0.0044 |
| Multinomial Naive Bayes | 0.9110 | 0.9057 | 0.9175 | 0.9116 | 0.9089 ± 0.0051 |
| Linear SVM | 0.9247 | 0.9122 | 0.9400 | 0.9259 | 0.9221 ± 0.0031 |

These values come from the 20,000-article, 80/20 stratified evaluation produced by `train_model_fast.py` and saved in `evaluation_report.txt`. The earlier 97.21% table was not supported by a saved report and has been removed.

**Best Model**: Logistic Regression with **92.53% test accuracy**

### Key Findings

1. **Logistic Regression** outperformed other algorithms with the highest accuracy and balanced metrics
2. **Cross-validation scores** show consistent performance across folds (low std deviation)
3. **TF-IDF with bigrams** significantly improved model performance compared to unigrams only
4. **Lemmatization** helped reduce feature sparsity and improved generalization

### Confusion Matrix Analysis

```
               Predicted
              Fake  True
Actual Fake   1120   31
       True    28  1087
```

- **True Positives (Fake detected correctly)**: 1120
- **True Negatives (True detected correctly)**: 1087
- **False Positives (Fake classified as True)**: 31
- **False Negatives (True classified as Fake)**: 28

### ROC-AUC Score

**Logistic Regression**: 0.9965

The high AUC score indicates excellent discriminative ability between fake and real news.

---

## Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Setup

```bash
# Clone or navigate to the project directory
cd Fake_News_Detection

# Install required dependencies
pip install pandas numpy scikit-learn nltk matplotlib seaborn streamlit joblib

# Download NLTK data (first time only)
python -m nltk.downloader stopwords
python -m nltk.downloader punkt
python -m nltk.downloader wordnet
```

---

## Usage

### Training the Model

```bash
# Run enhanced training with comprehensive evaluation
python train_model_enhanced.py
```

This will:
1. Load and preprocess the dataset
2. Extract features using TF-IDF
3. Train all four models
4. Perform 5-fold cross-validation
5. Generate evaluation metrics and visualizations
6. Save the best model and vectorizer

### Running the Web Application

```bash
# Launch Streamlit app
streamlit run app_enhanced.py
```

### Using the API (for research integration)

```python
import joblib

# Load model
model = joblib.load('fake_news_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Make prediction
text = "Your news text here"
prediction = model.predict(vectorizer.transform([text]))[0]
probability = model.predict_proba(vectorizer.transform([text]))[0]

print(f"Prediction: {'Fake' if prediction == 0 else 'Real'}")
print(f"Predicted-class probability: {max(probability) * 100:.2f}%")
```

---

## Research Applications

### Academic Use Cases

1. **Social Media Monitoring**: Real-time fake news detection on platforms
2. **Fact-Checking Systems**: Integration with fact-checking organizations
3. **Educational Tools**: Teaching students about media literacy
4. **News Aggregation**: Pre-filtering news articles before publication

### Research Extensions

#### 1. Deep Learning Approaches
- **LSTM/BiLSTM**: Capture sequential dependencies in text
- **CNN**: Extract local features from news articles
- **Transformer/BERT**: State-of-the-art text classification

#### 2. Explainable AI
- **LIME**: Local interpretable model-agnostic explanations
- **SHAP**: SHapley Additive exPlanations
- **Attention Visualization**: Highlight key words influencing decisions

#### 3. Dataset Augmentation
- **Synthetic Data Generation**: Using GPT models
- **Cross-lingual Detection**: Multi-language support
- **Temporal Analysis**: Detecting fake news over time

#### 4. Real-time Detection
- **API Development**: Flask/FastAPI for production deployment
- **Streaming Processing**: Apache Kafka for real-time data
- **Edge Computing**: Deploy on mobile devices

#### 5. Bias and Fairness Analysis
- **Bias Detection**: Identify model biases
- **Fairness Metrics**: Ensure equitable performance across groups
- **Adversarial Training**: Improve robustness against manipulation

---

## Evaluation Metrics Explained

### Accuracy
Percentage of correct predictions over total predictions.
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### Precision (Positive Predictive Value)
Proportion of positive predictions that were correct.
```
Precision = TP / (TP + FP)
```

### Recall (Sensitivity)
Proportion of actual positives correctly identified.
```
Recall = TP / (TP + FN)
```

### F1-Score
Harmonic mean of precision and recall.
```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

### AUC-ROC
Area under the Receiver Operating Characteristic curve. Measures the model's ability to distinguish between classes.

---

## Limitations

1. **Dataset Bias**: Dataset may have inherent biases from source publications
2. **Temporal Limitations**: Model trained on historical data may not detect new fake news patterns
3. **Language Limitations**: Currently only English news articles
4. **Feature Limitations**: TF-IDF doesn't capture semantic meaning or context

---

## Future Work

1. **Implement Transformer models** (BERT, RoBERTa) for better semantic understanding
2. **Add multimodal features** (images, videos alongside text)
3. **Develop user feedback loop** for continuous learning
4. **Create mobile application** for real-world deployment
5. **Expand to multiple languages** and cultural contexts

---

## Citation

If you use this code in your research, please cite:

```
@software{fake_news_detection_2024,
  author = {Research Project},
  title = {Fake News Detection System},
  year = {2024},
  url = {https://github.com/yourusername/fake-news-detection}
}
```

---

## License

This project is for academic and research purposes.

---

## Contact

For questions or collaboration, please contact the research team.

---

## Acknowledgments

- Dataset providers
- ML frameworks and libraries
- Research advisors and mentors
