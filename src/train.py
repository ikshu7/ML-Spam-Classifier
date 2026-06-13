import os
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "mail_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")

df = pd.read_csv(DATA_PATH, encoding='latin-1')
df = df[['Category', 'Message']]

# Preprocess
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['Message'] = df['Message'].apply(clean_text)
df['Category'] = df['Category'].map({'ham': 0, 'spam': 1})

X = df['Message']
y = df['Category']

# Feature extraction
vectorizer = TfidfVectorizer(stop_words='english')
X_tfidf = vectorizer.fit_transform(X)

# Model training
model = LogisticRegression()
model.fit(X_tfidf, y)

# Save model + vectorizer
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
with open(MODEL_PATH, "wb") as f:
    pickle.dump((vectorizer, model), f)

print("Model trained and saved to:", MODEL_PATH)
