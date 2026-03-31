# Quick Reference Guide

## 🚀 Quick Start (5 minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data
python -c "import nltk; nltk.download('stopwords')"

# 3. Run the notebook
jupyter notebook fake_news_alert_predict.ipynb

# 4. Or run the Python script
python example_usage.py
```

## 📊 Dataset Format

Your CSV should have these columns:
```
id | title | author | text | label
```

Where `label` is:
- `0` = Real news
- `1` = Fake news

Download sample dataset: [Kaggle Fake News Detection](https://www.kaggle.com/datasets/mdferozahmedafm/fake-news-detection)

## 📚 Documentation Files

| File | Purpose |
|------|---------|
| [README.md](README.md) | Full project overview and guide |
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Detailed installation and troubleshooting |
| [CHANGELOG.md](CHANGELOG.md) | Version history and roadmap |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute to the project |

## 🔍 Model Overview

```python
# The pipeline:
Raw Text → Preprocessing → Stemming → Stop Word Removal → TF-IDF → Logistic Regression → Prediction
```

**Main Steps:**
1. Load & explore data
2. Clean missing values
3. Preprocess text (remove special chars, lowercase)
4. Apply Porter Stemming
5. Remove English stopwords
6. Vectorize with TF-IDF
7. Train Logistic Regression
8. Evaluate with accuracy score

## 💻 Code Examples

### Train Model
```python
from example_usage import train_model

model, vectorizer, accuracy = train_model('fake_news.csv')
print(f"Accuracy: {accuracy:.4f}")
```

### Make Predictions
```python
from example_usage import predict_news

text = "Your news article here..."
prediction, probability = predict_news(text, model, vectorizer)

if prediction == 1:
    print("FAKE NEWS")
else:
    print("REAL NEWS")
```

## 📦 Dependencies

Core packages:
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **nltk**: NLP (stemming, stopwords)
- **scikit-learn**: Machine learning
- **jupyter**: Interactive notebooks

## 🛠️ Troubleshooting

**"No module named 'nltk'"**
```bash
pip install nltk
python -c "import nltk; nltk.download('stopwords')"
```

**"FileNotFoundError: fake_news.csv"**
- Download from Kaggle
- Use the sample data in the notebook

**"MemoryError"**
- Use smaller dataset subset
- Close other applications
- Increase RAM

See [SETUP_GUIDE.md](SETUP_GUIDE.md) for more troubleshooting.

## 📁 Project Structure

```
fake_news_alert_prediction/
├── fake_news_alert_predict.ipynb    # Main notebook
├── example_usage.py                 # Standalone script
├── requirements.txt                 # Dependencies
├── README.md                        # Full documentation
├── SETUP_GUIDE.md                   # Setup instructions
├── CHANGELOG.md                     # Version history
├── CONTRIBUTING.md                  # Contribution guide
├── LICENSE                          # MIT License
├── .gitignore                       # Git patterns
└── .github/
    ├── workflows/ci.yml             # CI/CD pipeline
    └── ISSUE_TEMPLATE/              # Issue templates
```

## 🤝 Contributing

Found a bug or want to suggest a feature?

1. **Report Bug**: Use `.github/ISSUE_TEMPLATE/bug_report.md`
2. **Suggest Feature**: Use `.github/ISSUE_TEMPLATE/feature_request.md`
3. **Contribute Code**: See [CONTRIBUTING.md](CONTRIBUTING.md)

## 📈 Next Steps

1. ✅ Setup environment
2. ✅ Download dataset
3. ✅ Run notebook
4. ⬜ Experiment with parameters
5. ⬜ Try different models
6. ⬜ Create custom predictions

## 🔗 Resources

- [scikit-learn Documentation](https://scikit-learn.org/)
- [NLTK Book](https://www.nltk.org/book/)
- [Kaggle Datasets](https://www.kaggle.com/)
- [Python Official Docs](https://docs.python.org/3/)

## 📞 Support

- Check [SETUP_GUIDE.md](SETUP_GUIDE.md) for FAQs
- Review existing GitHub issues
- Create a new issue with details

## 📝 License

MIT License - See [LICENSE](LICENSE) file

---

**Happy Learning!** 🎓

*Last updated: March 31, 2026*
