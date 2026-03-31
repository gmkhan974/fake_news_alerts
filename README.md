# Fake News Alert Prediction

A machine learning project to detect and classify fake news articles using Natural Language Processing (NLP) and Logistic Regression.

## Overview

This project uses machine learning techniques to identify whether a news article is real or fake based on its content, author, and title. The model employs text preprocessing with stemming and TF-IDF vectorization to achieve accurate predictions.

## Features

- **Text Preprocessing**: Removes special characters, converts to lowercase, and applies Porter Stemming
- **Stopword Removal**: Filters out common English words that don't contribute to classification
- **TF-IDF Vectorization**: Converts text data into numerical features for model training
- **Logistic Regression Model**: Trained classifier for binary classification (Real/Fake)
- **Accuracy Metrics**: Evaluates model performance on test data

## Dataset

The project expects a CSV file with the following columns:
- `id`: Unique identifier for the news article
- `title`: Title of the news article
- `author`: Author of the article
- `text`: Main text content of the article
- `label`: Classification label (0 = Real news, 1 = Fake news)

**Dataset Source**: [Kaggle - Fake News Detection Dataset](https://www.kaggle.com/datasets/mdferozahmedafm/fake-news-detection)

## Installation

### Prerequisites
- Python 3.7+
- pip package manager

### Setup

1. Clone this repository:
```bash
git clone https://github.com/yourusername/fake-news-alert-prediction.git
cd fake-news-alert-prediction
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

4. Download the dataset from Kaggle and place it in the project directory as `fake_news.csv`

## Usage

1. Open the Jupyter notebook:
```bash
jupyter notebook fake_news_alert_predict.ipynb
```

2. Run the cells sequentially to:
   - Load and explore the dataset
   - Preprocess the text data
   - Train the model
   - Evaluate performance

3. Make predictions on new articles:
```python
# Example prediction
sample_text = "Your news article text here"
processed_text = stemming(sample_text)
prediction = model.predict([vectorizer.transform([processed_text])])
print("Fake" if prediction[0] == 1 else "Real")
```

## Project Structure

```
fake_news_alert_prediction/
├── fake_news_alert_predict.ipynb    # Main Jupyter notebook
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
├── LICENSE                           # MIT License
├── .gitignore                        # Git ignore rules
└── CONTRIBUTING.md                   # Contribution guidelines
```

## Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **nltk**: Natural Language Processing (stemming, stopwords)
- **scikit-learn**: Machine learning algorithms and utilities
- **jupyter**: Interactive notebooks (optional for development)

See `requirements.txt` for specific versions.

## Model Architecture

1. **Data Loading**: Read CSV file with news articles
2. **Data Cleaning**: Fill missing values with empty strings
3. **Feature Engineering**: Combine author and title as additional features
4. **Text Preprocessing**: Apply stemming and stopword removal
5. **Vectorization**: Convert text to TF-IDF feature vectors
6. **Train-Test Split**: Divide data (typically 80-20 split)
7. **Model Training**: Fit Logistic Regression classifier
8. **Evaluation**: Calculate accuracy score on test data

## Results

The model achieves competitive accuracy on the fake news detection task. Performance metrics include:
- Training accuracy
- Test accuracy
- Classification accuracy score

## Future Improvements

- [ ] Implement advanced NLP models (BERT, Transformer-based models)
- [ ] Add cross-validation for more robust evaluation
- [ ] Implement deep learning models (LSTM, CNN)
- [ ] Create a Flask/FastAPI web application for real-time predictions
- [ ] Add confusion matrix and ROC curves for detailed analysis
- [ ] Implement feature importance analysis
- [ ] Extend to multi-language support

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Author

Machine Learning Codanics

## Disclaimer

This project is for educational purposes. The model's predictions should be used as a tool to assist in news verification, not as the sole source of truth.

## References

- [Fake News Detection on Kaggle](https://www.kaggle.com/datasets/mdferozahmedafm/fake-news-detection)
- [scikit-learn Documentation](https://scikit-learn.org/)
- [NLTK Documentation](https://www.nltk.org/)
- [Porter Stemmer Algorithm](https://tartarus.org/martin/PorterStemmer/)

## Support

For questions or issues, please open an issue on GitHub or contact the project maintainers.

---

**Last Updated**: 2026
