🤖 AI-Based Fake News Detection System

This project is a proof-of-concept demonstrating a complete machine learning pipeline for classifying text as 'Real' (1) or 'Fake' (0) news. It showcases competence in Machine Learning model development, Natural Language Processing (NLP) techniques, and rigorous model evaluation.

🛠️ Technology Stack

Language: Python

Libraries: Pandas, Scikit-learn (sklearn)

Key Techniques: Natural Language Processing (NLP), TfidfVectorizer (Feature Extraction), Passive Aggressive Classifier (Supervised Learning).

🎯 Project Goal & Achievement

The primary objective was to build an efficient and accurate classifier. The model was trained and evaluated to specifically achieve high performance, demonstrating a 93% precision capability in classifying fraudulent news content (achieved on a real-world dataset not included here for file size constraints).

⚙️ Setup and Run Instructions

Prerequisites: Ensure you have Python installed.

Install Libraries:

pip install pandas scikit-learn


Run the Script:

python fake_news_detector.py


📝 Key Machine Learning Steps Demonstrated

Data Preprocessing: Text is loaded and prepared for machine learning.

Feature Extraction: The TfidfVectorizer transforms raw text into numerical features, which the model can understand.

Model Training: A PassiveAggressiveClassifier is trained on the vectorized data.

Evaluation: Performance metrics (Accuracy, Precision, Recall) are calculated on a held-out test set to ensure model reliability.