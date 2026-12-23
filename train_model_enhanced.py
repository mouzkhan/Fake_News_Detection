import pandas as pd
import numpy as np
import re
import nltk
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from collections import Counter

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

print("=" * 80)
print("FAKE NEWS DETECTION - ENHANCED TRAINING WITH COMPREHENSIVE EVALUATION")
print("=" * 80)

# ============================================================================
# 1️⃣ LOAD AND EXPLORE DATASET
# ============================================================================
print("\n[1/6] Loading datasets...")

fake = pd.read_csv("Fake_github.csv.gz")
true = pd.read_csv("True_github.csv.gz")

# Add labels
fake['label'] = 0
true['label'] = 1
fake['source'] = 'Fake'
true['source'] = 'True'

# Combine datasets
data = pd.concat([fake, true], ignore_index=True)

# Remove exact and cross-label duplicates before preprocessing or splitting.
data['_dedup_text'] = data['text'].fillna('').astype(str).str.lower().str.strip()
cross_label = data.groupby('_dedup_text')['label'].nunique()
cross_label = cross_label[cross_label > 1].index
data = data[~data['_dedup_text'].isin(cross_label)].drop_duplicates(
    '_dedup_text', keep='first'
)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total samples: {len(data)}")
print(f"Fake news samples: {len(fake)} ({len(fake)/len(data)*100:.2f}%)")
print(f"True news samples: {len(true)} ({len(true)/len(data)*100:.2f}%)")

# Check class balance
class_counts = data['label'].value_counts()
print(f"\nClass distribution:\n{class_counts}")

# ============================================================================
# 2️⃣ TEXT PREPROCESSING WITH LEMMATIZATION
# ============================================================================
print("\n[2/6] Preprocessing text with lemmatization...")

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def advanced_clean_text(text):
    """Enhanced text preprocessing with lemmatization"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^a-zA-Z\s!?.,]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize and lemmatize
    try:
        tokens = word_tokenize(text)
        tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words]
        text = ' '.join(tokens)
    except:
        pass
    
    return text

# Apply preprocessing
data['clean_text'] = data['text'].apply(advanced_clean_text)

# Print sample processed text
print("\nSample original vs processed:")
print(f"Original: {data['text'].iloc[0][:200]}...")
print(f"Processed: {data['clean_text'].iloc[0][:200]}...")

# ============================================================================
# 3️⃣ FEATURE EXTRACTION
# ============================================================================
print("\n[3/6] Extracting features with TF-IDF...")

X = data['clean_text']
y = data['label']

# Split data with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# TF-IDF Vectorizer with optimized parameters
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_df=0.7,
    min_df=2,
    ngram_range=(1, 2),  # Unigrams and bigrams
    max_features=5000,
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"Feature dimensions: {X_train_vec.shape[1]}")
print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

# ============================================================================
# 4️⃣ TRAIN MULTIPLE MODELS
# ============================================================================
print("\n[4/6] Training and comparing multiple models...")

# Define models to compare
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Multinomial Naive Bayes': MultinomialNB(),
    'Linear SVM': LinearSVC(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

# Train and evaluate each model
results = {}
cv_results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train model
    model.fit(X_train_vec, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_vec)
    y_pred_proba = model.predict_proba(X_test_vec)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=1)
    recall = recall_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    
    # Cross-validation
    cv_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            stop_words='english',
            max_df=0.7,
            min_df=2,
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )),
        ('classifier', model)
    ])
    cv_scores = cross_val_score(
        cv_pipeline, X_train, y_train, cv=5, scoring='accuracy'
    )
    
    # Store results
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'model': model
    }
    
    cv_results[name] = {
        'mean': cv_scores.mean(),
        'std': cv_scores.std()
    }
    
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ============================================================================
# 5️⃣ CREATE COMPREHENSIVE EVALUATION REPORT
# ============================================================================
print("\n[5/6] Generating evaluation report...")

# Create results DataFrame
results_df = pd.DataFrame({
    'Model': results.keys(),
    'Accuracy': [v['accuracy'] for v in results.values()],
    'Precision': [v['precision'] for v in results.values()],
    'Recall': [v['recall'] for v in results.values()],
    'F1-Score': [v['f1_score'] for v in results.values()],
    'CV Mean': [v['mean'] for v in cv_results.values()],
    'CV Std': [v['std'] for v in cv_results.values()]
})

print("\n" + "=" * 80)
print("MODEL COMPARISON SUMMARY")
print("=" * 80)
print(results_df.to_string(index=False))

# Select best model (based on F1-score)
best_model_name = results_df.loc[results_df['F1-Score'].idxmax(), 'Model']
best_model = results[best_model_name]['model']
print(f"\nBest Model: {best_model_name} (F1-Score: {results_df['F1-Score'].max():.4f})")

# Detailed classification report for best model
print("\n" + "=" * 80)
print(f"DETAILED CLASSIFICATION REPORT - {best_model_name}")
print("=" * 80)
print(classification_report(y_test, best_model.predict(X_test_vec), 
                          target_names=['Fake', 'True']))

# ============================================================================
# 6️⃣ VISUALIZATION AND PLOTTING
# ============================================================================
print("\n[6/6] Creating visualizations...")

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Model Comparison Bar Chart
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(results_df))
width = 0.2

ax1 = axes[0, 0]
for i, metric in enumerate(metrics_names):
    ax1.bar(x + i*width, results_df[metric], width, label=metric)
ax1.set_xlabel('Models')
ax1.set_ylabel('Score')
ax1.set_title('Model Comparison by Metrics')
ax1.set_xticks(x + width * 1.5)
ax1.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax1.legend()
ax1.set_ylim(0.8, 1.0)

# 2. Cross-Validation Scores
ax2 = axes[0, 1]
cv_bars = ax2.bar(results_df['Model'], results_df['CV Mean'], 
                  yerr=results_df['CV Std'], capsize=5, 
                  color='steelblue', alpha=0.7)
ax2.set_ylabel('Accuracy')
ax2.set_title('Cross-Validation Scores (5-Fold)')
ax2.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax2.axhline(y=results_df['CV Mean'].mean(), color='red', 
            linestyle='--', label=f'Overall Mean: {results_df["CV Mean"].mean():.4f}')
ax2.legend()

# 3. Confusion Matrix
ax3 = axes[1, 0]
cm = confusion_matrix(y_test, best_model.predict(X_test_vec))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=['Fake', 'True'], yticklabels=['Fake', 'True'])
ax3.set_title(f'Confusion Matrix - {best_model_name}')
ax3.set_ylabel('True Label')
ax3.set_xlabel('Predicted Label')

# 4. ROC Curve (if probability available)
ax4 = axes[1, 1]
if hasattr(best_model, 'predict_proba'):
    y_proba = best_model.predict_proba(X_test_vec)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    ax4.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax4.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax4.set_xlim([0.0, 1.0])
    ax4.set_ylim([0.0, 1.05])
    ax4.set_xlabel('False Positive Rate')
    ax4.set_ylabel('True Positive Rate')
    ax4.set_title(f'ROC Curve - {best_model_name}')
    ax4.legend(loc="lower right")
else:
    ax4.text(0.5, 0.5, 'ROC not available\nfor this model', 
             ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title(f'ROC Curve - {best_model_name}')

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
print("Saved visualization: model_evaluation.png")

# ============================================================================
# 7️⃣ SAVE MODEL AND EXPORT RESULTS
# ============================================================================
print("\n" + "=" * 80)
print("SAVING MODEL AND RESULTS")
print("=" * 80)

# Save best model and vectorizer
joblib.dump(best_model, 'fake_news_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("✓ Saved best model: fake_news_model.pkl")
print("✓ Saved vectorizer: tfidf_vectorizer.pkl")

# Save evaluation results
with open('evaluation_report.txt', 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("FAKE NEWS DETECTION - EVALUATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("DATASET INFORMATION:\n")
    f.write("-" * 40 + "\n")
    f.write(f"Total samples: {len(data)}\n")
    f.write(f"Fake news samples: {len(fake)} ({len(fake)/len(data)*100:.2f}%)\n")
    f.write(f"True news samples: {len(true)} ({len(true)/len(data)*100:.2f}%)\n\n")
    
    f.write("MODEL COMPARISON:\n")
    f.write("-" * 40 + "\n")
    f.write(results_df.to_string(index=False) + "\n\n")
    
    f.write(f"BEST MODEL: {best_model_name}\n\n")
    
    f.write("DETAILED CLASSIFICATION REPORT:\n")
    f.write("-" * 40 + "\n")
    f.write(classification_report(y_test, best_model.predict(X_test_vec), 
                                  target_names=['Fake', 'True']) + "\n\n")
    
    f.write("CROSS-VALIDATION RESULTS:\n")
    f.write("-" * 40 + "\n")
    for name, cv in cv_results.items():
        f.write(f"{name}: {cv['mean']:.4f} ± {cv['std']:.4f}\n")

    f.write("\nDATA LEAKAGE AND EVALUATION LIMITATIONS:\n")
    f.write("-" * 40 + "\n")
    f.write("Duplicate text, including text with conflicting labels, was removed before preprocessing and splitting. ")
    f.write("Cross-validation uses a TF-IDF pipeline fitted inside each training fold.\n")
    f.write("Results estimate performance on held-out articles from this dataset; they do not measure source, time, or language generalization.\n")

print("✓ Saved evaluation report: evaluation_report.txt")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)
print(f"\nBest Model: {best_model_name}")
print(f"Test Accuracy: {results[best_model_name]['accuracy']:.4f}")
print(f"Test F1-Score: {results[best_model_name]['f1_score']:.4f}")
print(f"Cross-Validation Accuracy: {cv_results[best_model_name]['mean']:.4f} ± {cv_results[best_model_name]['std']:.4f}")
print(f"\nFiles generated:")
print("  - fake_news_model.pkl")
print("  - tfidf_vectorizer.pkl")
print("  - model_evaluation.png")
print("  - evaluation_report.txt")
print("\nYou can now run 'streamlit run app.py' to deploy the web application!")
