import pandas as pd
import numpy as np
import re
import nltk
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def print_section(title):
    print(f"\n{'-'*60}")
    print(f"{title}")
    print(f"{'-'*60}\n")

# --- English Filtering ---
def is_english(text):
    if not isinstance(text, str): return False
    # Simple heuristic: check for common English stopwords
    words = set(re.sub(r"[^a-zA-Z\s]", "", text.lower()).split())
    common_stops = {'the', 'is', 'and', 'to', 'of', 'in', 'it', 'that', 'was', 'for'}
    return len(words.intersection(common_stops)) > 0

# 2. Preprocessing
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    stemmed_words = [stemmer.stem(word) for word in filtered_words]
    return " ".join(stemmed_words)

# 3. Labeling
def get_sentiment(text):
    analysis = TextBlob(text)
    if analysis.sentiment.polarity > 0:
        return 'Positive'
    elif analysis.sentiment.polarity < 0:
        return 'Negative'
    else:
        return 'Neutral'

def main():
    # 1. Loading Data
    print_section("1. LOADING DATA")
    try:
        df = pd.read_csv('youtube_comments.csv')
        print(f"Successfully loaded 'youtube_comments.csv'")
        print(f"Total Rows (Raw): {len(df)}")
    except FileNotFoundError:
        print("Error: File not found.")
        return

    print_section("1.5 FILTERING FOR ENGLISH")
    print("Filtering for English comments...")
    df['is_english'] = df['Comment'].apply(is_english)
    df_english = df[df['is_english']].copy()
    print(f"Rows removed: {len(df) - len(df_english)}")
    print(f"Total Rows (English): {len(df_english)}")
    df = df_english # Continue with filtered data

    print_section("2. PREPROCESSING TEXT")
    print("Cleaning text (this may take a moment)...")
    df['cleaned_text'] = df['Comment'].apply(preprocess_text)
    df = df[df['cleaned_text'] != ""]
    print(f"Rows after cleaning: {len(df)}")

    print_section("3. LABELING DATA (TextBlob)")
    df['sentiment'] = df['cleaned_text'].apply(get_sentiment)
    print("Sentiment Distribution (Final):")
    print(df['sentiment'].value_counts())

    # ============================================
    # CLASS BALANCING (PARTIAL UNDERSAMPLING)
    # ============================================
    print_section("CLASS BALANCING")
    # 1. Pisahkan per kelas (SESUAI LABEL ASLI)
    df_pos = df[df['sentiment'] == 'Positive']
    df_neg = df[df['sentiment'] == 'Negative']
    df_neu = df[df['sentiment'] == 'Neutral']

    print("Before balancing:")
    print(df['sentiment'].value_counts())

    # 2. Partial undersampling Neutral (deterministik)
    TARGET_NEUTRAL = 4000

    df_neu_under = df_neu.sample(
        n=min(TARGET_NEUTRAL, len(df_neu)),
        random_state=42
    )

    # 3. Gabungkan kembali (TANPA shuffle global)
    df_balanced = pd.concat(
        [df_pos, df_neg, df_neu_under],
        axis=0
    )

    print("\nAfter balancing:")
    print(df_balanced['sentiment'].value_counts())
    
    # Save Class Distribution Plot
    plt.figure(figsize=(8, 6))
    sns.countplot(x='sentiment', data=df_balanced, palette='viridis')
    plt.title('Sentiment Class Distribution After Balancing')
    plt.xlabel('Sentiment')
    plt.ylabel('Number of Comments')
    plt.savefig('class_distribution.png')
    print("Saved class_distribution.png")

    # 4. Feature Extraction
    print_section("4. FEATURE EXTRACTION (TF-IDF)")
    print("Vectorizing text with max_features=5000, ngram_range=(1, 1)...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 1))
    X = tfidf.fit_transform(df_balanced['cleaned_text'])
    y = df_balanced['sentiment']
    print(f"Feature Matrix Shape: {X.shape}")

    # 5. Training
    print_section("5. TRAINING KNN MODEL")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    k = 21
    metric = 'cosine'
    weights = 'distance'

    print(f"Training with K={k}, Metric='{metric}', Weights='{weights}'...")
    knn = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
    knn.fit(X_train, y_train)
    print("Model trained successfully.")
    
    # Validation Metrics
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    
    # Save Metrics
    with open('model_metrics.json', 'w') as f:
        json.dump({'accuracy': accuracy, 'k': k}, f)
        
    # Save Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=knn.classes_, yticklabels=knn.classes_)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('confusion_matrix.png')
    print("Saved confusion_matrix.png")

    # 6. Exporting
    print_section("6. EXPORTING MODEL AND VECTORIZER")
    model_filename = 'sentiment_knn_model.pkl'
    vectorizer_filename = 'tfidf_vectorizer.pkl'

    print(f"Saving model to {model_filename}...")
    joblib.dump(knn, model_filename)

    print(f"Saving vectorizer to {vectorizer_filename}...")
    joblib.dump(tfidf, vectorizer_filename)

    print("Export complete.")

if __name__ == "__main__":
    main()
