import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# 1️⃣ Load dataset
fake = pd.read_csv("Fake_github.csv.gz")
true = pd.read_csv("True_github.csv.gz")

fake['label'] = 0
true['label'] = 1

data = pd.concat([fake, true])

# Prevent duplicate articles or conflicting labels from appearing across splits.
data['_dedup_text'] = data['text'].fillna('').astype(str).str.lower().str.strip()
cross_label = data.groupby('_dedup_text')['label'].nunique()
cross_label = cross_label[cross_label > 1].index
data = data[~data['_dedup_text'].isin(cross_label)].drop_duplicates(
    '_dedup_text', keep='first'
)
data = data.sample(frac=1)

# 2️⃣ Add demo examples
extra_real_demo = pd.DataFrame({
    'text': [
        'Donald Trump is the president of United States Of America',
        'NASA successfully landed the Perseverance rover on Mars, sending back high-resolution images of the Martian surface.',
        'The United Nations declared 2026 as the International Year of Sustainable Energy for All.'
    ],
    'label': [1, 1, 1]
})

extra_fake_demo = pd.DataFrame({
    'text': [
        'Scientists have discovered a hidden city of dragons under the Sahara desert that breathe fire at night.',
        'Aliens have secretly taken over the White House and are controlling global politics.',
        'Time travel is now possible using smartphones according to a leaked tech report.'
    ],
    'label': [0, 0, 0]
})

data = pd.concat([data, extra_real_demo, extra_fake_demo])
data = data.sample(frac=1)

# 3️⃣ Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

data['text'] = data['text'].apply(clean_text)

# 4️⃣ Split
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5️⃣ Vectorizer & model
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_vec, y_train)

# 6️⃣ Save model & vectorizer
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("✅ Model and vectorizer saved successfully!")
