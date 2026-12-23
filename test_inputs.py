import joblib
import re

model = joblib.load('fake_news_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

print('='*80)
print('TESTING INPUTS WITH IMPROVED MODEL')
print('='*80)

# Test cases
test_cases = [
    'donald trump is president of usa',
    'nasa successfully landed the perseverance rover on mars',
    'scientists discovered dragons under sahara desert',
    'time travel is possible using smartphones',
    'the united nations declared 2026 as international year of sustainable energy'
]

for text in test_cases:
    text_clean = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    text_clean = re.sub(r'\s+', ' ', text_clean).strip()
    
    text_vec = vectorizer.transform([text_clean])
    prediction = model.predict(text_vec)[0]
    probability = model.predict_proba(text_vec)[0]
    
    print(f'\nInput: "{text}"')
    print(f'Prediction: {("REAL" if prediction == 1 else "FAKE"):>10}')
    print(f'Predicted-class probability: Fake={probability[0]:.2%}, Real={probability[1]:.2%}')
    print('-'*40)

print('\n' + '='*80)
print('RESULT: Demo predictions only; correctness was not established by these examples.')
print('='*80)
