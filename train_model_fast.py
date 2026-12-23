import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib

print("=" * 80)
print("FAKE NEWS DETECTION - FAST TRAINING FOR RESEARCH")
print("=" * 80)

# ============================================================================
# 1️⃣ LOAD DATASET (LIMITED SAMPLE FOR SPEED)
# ============================================================================
print("\n[1/5] Loading dataset...")

fake = pd.read_csv("Fake_github.csv.gz")
true = pd.read_csv("True_github.csv.gz")

# Add labels
fake['label'] = 0
true['label'] = 1

# Remove exact and cross-label duplicates before sampling or splitting.
data_for_deduplication = pd.concat([fake, true], ignore_index=True)
data_for_deduplication['_dedup_text'] = (
    data_for_deduplication['text'].fillna('').astype(str).str.lower().str.strip()
)
cross_label = (
    data_for_deduplication.groupby('_dedup_text')['label'].nunique()
)
cross_label = cross_label[cross_label > 1].index
data_for_deduplication = data_for_deduplication[
    ~data_for_deduplication['_dedup_text'].isin(cross_label)
].drop_duplicates('_dedup_text', keep='first')

fake = data_for_deduplication[data_for_deduplication['label'] == 0].copy()
true = data_for_deduplication[data_for_deduplication['label'] == 1].copy()

# Use a subset for faster training (10,000 samples each)
sample_size_fake = min(10000, len(fake))
sample_size_true = min(10000, len(true))
fake_sample = fake.sample(n=sample_size_fake, random_state=42)
true_sample = true.sample(n=sample_size_true, random_state=42)

data = pd.concat([fake_sample, true_sample]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total samples: {len(data)} (10k fake + 10k true)")
print(f"Fake: {len(fake_sample)}, True: {len(true_sample)}")

# ============================================================================
# 2️⃣ TEXT PREPROCESSING (SIMPLIFIED)
# ============================================================================
print("\n[2/5] Preprocessing text...")

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

data['clean_text'] = data['text'].apply(clean_text)

# ============================================================================
# 3️⃣ FEATURE EXTRACTION
# ============================================================================
print("\n[3/5] Extracting features...")

X = data['clean_text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)}, Test: {len(X_test)}")

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_df=0.7,
    ngram_range=(1, 2),
    max_features=10000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"Features: {X_train_vec.shape[1]}")

# ============================================================================
# 4️⃣ TRAIN MODELS
# ============================================================================
print("\n[4/5] Training models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Multinomial NB': MultinomialNB(),
    'Linear SVM': LinearSVC(random_state=42, max_iter=1000)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_vec, y_train)
    
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    cv_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            stop_words='english',
            max_df=0.7,
            ngram_range=(1, 2),
            max_features=10000
        )),
        ('classifier', model)
    ])
    cv_scores = cross_val_score(cv_pipeline, X_train, y_train, cv=5)
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'model': model
    }
    
    print(f"  Accuracy: {accuracy:.4f} | F1: {f1:.4f} | CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ============================================================================
# 5️⃣ SELECT BEST MODEL AND SAVE
# ============================================================================
print("\n[5/5] Saving best model...")

best_name = max(results.keys(), key=lambda k: results[k]['f1'])
best_model = results[best_name]['model']

print(f"\nBest Model: {best_name}")
print(f"F1-Score: {results[best_name]['f1']:.4f}")

# Save model
joblib.dump(best_model, "fake_news_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel saved.")

# ============================================================================
# PRINT COMPREHENSIVE REPORT
# ============================================================================
print("\n" + "=" * 80)
print("FINAL RESULTS")
print("=" * 80)

print("\nModel Performance Summary:")
print("-" * 80)
print(f"{'Model':<20} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'CV':<12}")
print("-" * 80)

for name, metrics in results.items():
    print(f"{name:<20} {metrics['accuracy']:.4f}  {metrics['precision']:.4f}  "
          f"{metrics['recall']:.4f}  {metrics['f1']:.4f}  "
          f"{metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")

print("\n" + "=" * 80)
print(f"BEST MODEL: {best_name}")
print(f"Test Accuracy: {results[best_name]['accuracy']:.4f}")
print(f"Test F1-Score: {results[best_name]['f1']:.4f}")
print(f"Cross-Validation: {results[best_name]['cv_mean']:.4f} ± {results[best_name]['cv_std']:.4f}")
print("=" * 80)

print("\nDetailed Classification Report:")
print("-" * 80)
print(classification_report(y_test, best_model.predict(X_test_vec), 
                          target_names=['Fake', 'True']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, best_model.predict(X_test_vec)))

with open("evaluation_report.txt", "w", encoding="utf-8") as report:
    report.write("FAKE NEWS DETECTION - EVALUATION REPORT\n")
    report.write("=" * 80 + "\n\n")
    report.write("DATASET AND SPLIT\n")
    report.write("-" * 40 + "\n")
    report.write(f"Source dataset: {len(data)} sampled articles\n")
    report.write(f"Fake examples: {len(fake_sample)}\n")
    report.write(f"True/real examples: {len(true_sample)}\n")
    report.write(f"Train/test split: 80/20, stratified\n")
    report.write(f"Training examples: {len(X_train)}\n")
    report.write(f"Test examples: {len(X_test)}\n")
    report.write(f"Cross-validation: 5-fold on the training set\n\n")
    report.write("MODEL COMPARISON\n")
    report.write("-" * 40 + "\n")
    report.write(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'CV mean +/- std':<20}\n")
    for name, metrics in results.items():
        report.write(
            f"{name:<20} {metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} "
            f"{metrics['recall']:<10.4f} {metrics['f1']:<10.4f} "
            f"{metrics['cv_mean']:.4f} +/- {metrics['cv_std']:.4f}\n"
        )
    report.write("\nBEST MODEL\n")
    report.write("-" * 40 + "\n")
    report.write(f"Model: {best_name}\n")
    report.write(f"Test accuracy: {results[best_name]['accuracy']:.4f}\n")
    report.write(f"Test precision: {results[best_name]['precision']:.4f}\n")
    report.write(f"Test recall: {results[best_name]['recall']:.4f}\n")
    report.write(f"Test F1-score: {results[best_name]['f1']:.4f}\n")
    report.write(f"5-fold CV accuracy: {results[best_name]['cv_mean']:.4f} +/- {results[best_name]['cv_std']:.4f}\n\n")
    report.write("DETAILED CLASSIFICATION REPORT\n")
    report.write("-" * 40 + "\n")
    report.write(classification_report(
        y_test,
        best_model.predict(X_test_vec),
        target_names=['Fake', 'True']
    ))
    report.write("\nCONFUSION MATRIX (rows=actual, columns=[Fake, True])\n")
    report.write(str(confusion_matrix(y_test, best_model.predict(X_test_vec))) + "\n")
    report.write("\nDATA LEAKAGE AND EVALUATION LIMITATIONS\n")
    report.write("-" * 40 + "\n")
    report.write("Duplicate text, including text with conflicting labels, was removed before splitting. ")
    report.write("Cross-validation uses a TF-IDF pipeline fitted within each training fold.\n")
    report.write("The held-out test set is from this dataset only; it does not establish performance on unseen sources, time periods, or languages.\n")

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)
print("\nFiles generated:")
print("  - fake_news_model.pkl")
print("  - tfidf_vectorizer.pkl")
print("\nRun 'streamlit run app_enhanced.py' to launch the web app!")
