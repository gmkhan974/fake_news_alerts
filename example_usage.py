"""
Example usage of the Fake News Detection model

This script demonstrates how to:
1. Load the dataset
2. Train the model
3. Make predictions on new articles

Requirements:
- Install dependencies: pip install -r requirements.txt
- Download dataset from Kaggle or use sample data
"""

import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import io

# Initialize stemmer
port_stem = PorterStemmer()

def preprocess_text(content):
    """
    Preprocess text by removing special characters, converting to lowercase,
    removing stopwords, and applying Porter stemming.
    
    Args:
        content (str): Raw text content
        
    Returns:
        str: Preprocessed text
    """
    # Remove special characters and digits
    stemmed_content = re.sub("[^a-zA-Z]", "", content)
    
    # Convert to lowercase
    stemmed_content = stemmed_content.lower()
    
    # Split into words
    stemmed_content = stemmed_content.split()
    
    # Apply stemming and remove stopwords
    stemmed_content = [
        port_stem.stem(word) 
        for word in stemmed_content 
        if word not in stopwords.words("english")
    ]
    
    # Join back into single string
    stemmed_content = " ".join(stemmed_content)
    
    return stemmed_content

def train_model(dataset_path=None):
    """
    Train the fake news detection model.
    
    Args:
        dataset_path (str): Path to CSV file. If None, uses sample data.
        
    Returns:
        tuple: (trained_model, vectorizer, accuracy_score)
    """
    
    # Load dataset
    if dataset_path:
        news_dataset = pd.read_csv(dataset_path)
    else:
        # Use sample data for testing
        data = '''id,title,author,text,label
1,Sample Fake News,Author1,This is fake content spreading misinformation,1
2,Sample Real News,Author2,This is real verified content,0
3,Fake Breaking News,Author3,False claims about events,1
4,Real Report,Author4,Verified news from reliable sources,0
5,Hoax Alert,Author5,Misleading fake news article,1
6,Fact Checked,Author6,True verified information,0
7,False Story,Author7,Another fake news item,1
8,Accurate News,Author8,Genuine real world news,0'''
        news_dataset = pd.read_csv(io.StringIO(data))
    
    print(f"Dataset loaded: {news_dataset.shape[0]} articles")
    print(f"Classes: {news_dataset['label'].value_counts().to_dict()}")
    
    # Clean missing values
    news_dataset = news_dataset.fillna("")
    
    # Create content feature
    news_dataset["content"] = (
        news_dataset["author"] + " " + news_dataset["title"]
    )
    
    # Preprocess text
    print("\nPreprocessing text...")
    news_dataset["text"] = news_dataset["text"].apply(preprocess_text)
    
    # Prepare features and target
    X = news_dataset["text"].values
    y = news_dataset["label"].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Vectorize text
    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=4000)
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # Train model
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vectorized, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_vectorized)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Training Complete!")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["Real News", "Fake News"]
    ))
    
    return model, vectorizer, accuracy

def predict_news(text, model, vectorizer):
    """
    Predict whether a news article is real or fake.
    
    Args:
        text (str): News article text
        model: Trained logistic regression model
        vectorizer: TF-IDF vectorizer
        
    Returns:
        tuple: (prediction, probability)
    """
    # Preprocess text
    processed_text = preprocess_text(text)
    
    # Vectorize
    text_vectorized = vectorizer.transform([processed_text])
    
    # Predict
    prediction = model.predict(text_vectorized)[0]
    probability = model.predict_proba(text_vectorized)[0]
    
    return prediction, probability

def main():
    """Main execution function"""
    
    print("=" * 60)
    print("FAKE NEWS DETECTION MODEL")
    print("=" * 60)
    
    # Train model (using sample data)
    print("\n1. TRAINING MODEL")
    print("-" * 60)
    model, vectorizer, accuracy = train_model()
    
    # Make predictions on sample articles
    print("\n2. MAKING PREDICTIONS ON SAMPLE ARTICLES")
    print("-" * 60)
    
    sample_articles = [
        {
            "title": "Breaking News: Scientists Discover New Energy Source",
            "text": "Researchers have successfully developed a new renewable energy source "
                   "that is clean and efficient"
        },
        {
            "title": "SHOCKING: Celebrities Plan Secret World Domination",
            "text": "Unverified sources claim celebrities are plotting to take over the world "
                   "in a secret conspiracy"
        },
        {
            "title": "Local Community Organizes Charity Event",
            "text": "Community members gathered to organize a charity event for the homeless. "
                   "The event will be held next month"
        }
    ]
    
    for i, article in enumerate(sample_articles, 1):
        print(f"\nArticle {i}:")
        print(f"Title: {article['title']}")
        
        prediction, probability = predict_news(article['text'], model, vectorizer)
        
        label = "FAKE" if prediction == 1 else "REAL"
        confidence = max(probability) * 100
        
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.2f}%")
        if prediction == 0:
            print(f"Real News Probability: {probability[0]*100:.2f}%")
            print(f"Fake News Probability: {probability[1]*100:.2f}%")
        else:
            print(f"Real News Probability: {probability[0]*100:.2f}%")
            print(f"Fake News Probability: {probability[1]*100:.2f}%")
    
    print("\n" + "=" * 60)
    print("Prediction Complete!")
    print("=" * 60)

if __name__ == "__main__":
    # Download required NLTK data
    import nltk
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("Downloading NLTK stopwords...")
        nltk.download('stopwords')
    
    # Run main
    main()
