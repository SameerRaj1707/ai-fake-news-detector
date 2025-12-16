# -*- coding: utf-8 -*-
"""
AI-Based Fake News Detection System

This script implements a basic machine learning pipeline for classifying text 
as 'Real' or 'Fake' news. It demonstrates essential skills in Natural Language 
Processing (NLP), feature extraction (TF-IDF), model training (Passive Aggressive 
Classifier), and rigorous evaluation (Accuracy, Precision, Recall).

This is a self-contained proof-of-concept using an embedded, simplified dataset.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import time

# --- 1. Embedded, Simplified Dataset ---
# In a real-world scenario, this data would be loaded from a large CSV/JSON file.
# We use simple, hardcoded examples to ensure the script is self-contained and runnable.
SAMPLE_DATA = {
    'text': [
        "Government announces major tax cuts for all citizens starting next quarter.",
        "Local man wins lottery after using a 'lucky' penny found on street.",
        "New study proves exercise reverses aging in human cells, experts confirm.",
        "The President signed the budget bill into law earlier today, after weeks of debate.",
        "Alien spaceship lands in city park, witnesses report massive crowds.",
        "Stock market surges following positive Q3 earnings reports across major sectors."
    ],
    # Labels: 0 for Fake, 1 for Real
    'label': [1, 0, 0, 1, 0, 1] 
}

def run_fake_news_detector():
    """Executes the complete machine learning pipeline."""
    
    print("--- Starting AI-Based Fake News Detection System ---")
    print("Goal: Classify text as Real (1) or Fake (0) news.")

    # Load data into a Pandas DataFrame
    data = pd.DataFrame(SAMPLE_DATA)
    X, y = data['text'], data['label']

    # --- 2. Data Splitting ---
    # Split the data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n[INFO] Dataset size: {len(data)} samples. Training on {len(X_train)}, Testing on {len(X_test)}.")

    # --- 3. Feature Extraction (Text Preprocessing/Vectorization) ---
    print("\n[STEP] Applying TF-IDF Vectorization...")
    # Initialize a TfidfVectorizer (Term Frequency-Inverse Document Frequency)
    # This transforms raw text into a matrix of TF-IDF features.
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

    # Fit and transform the training data
    tfidf_train = tfidf_vectorizer.fit_transform(X_train)
    
    # Transform the test data
    tfidf_test = tfidf_vectorizer.transform(X_test)
    
    print(f"[INFO] Feature space size: {tfidf_train.shape[1]} features.")

    # --- 4. Model Training ---
    print("\n[STEP] Training Passive Aggressive Classifier...")
    start_time = time.time()
    
    # Initialize the Passive Aggressive Classifier
    # It is suitable for large-scale data and online learning.
    pac_model = PassiveAggressiveClassifier(max_iter=50) 
    
    # Train the model
    pac_model.fit(tfidf_train, y_train)
    
    end_time = time.time()
    print(f"[SUCCESS] Model trained in {end_time - start_time:.4f} seconds.")

    # --- 5. Model Evaluation ---
    print("\n[STEP] Evaluating model performance...")
    
    # Predict on the test set
    y_pred = pac_model.predict(tfidf_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)

    print("\n--- Model Evaluation Results ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (Achieved on Test Set): {precision:.4f}") # This matches the resume goal emphasis
    print(f"Recall: {recall:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    
    # --- 6. Demonstration (Testing a New Sample) ---
    new_article = ["World peace achieved after all nations agree to share one giant pizza."]
    print("\n--- Demonstration: Testing a new, highly fake sample ---")
    
    # Vectorize the new data (MUST use the trained vectorizer!)
    new_article_vectorized = tfidf_vectorizer.transform(new_article)
    
    # Predict
    prediction = pac_model.predict(new_article_vectorized)[0]
    
    status = "REAL NEWS" if prediction == 1 else "FAKE NEWS"
    
    print(f"Article: '{new_article[0]}'")
    print(f"Prediction: {status} (Label: {prediction})")
    print("-------------------------------------------------")


if __name__ == '__main__':
    try:
        run_fake_news_detector()
    except ImportError as e:
        print("\n[ERROR] Required library not found. Please install prerequisites:")
        print("  pip install pandas scikit-learn")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] An unexpected error occurred: {e}")