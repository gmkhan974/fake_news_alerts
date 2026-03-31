# Setup Guide - Fake News Alert Prediction

Complete step-by-step guide to set up and run the Fake News Alert Prediction project.

## Table of Contents
1. [System Requirements](#system-requirements)
2. [Installation Steps](#installation-steps)
3. [Dataset Setup](#dataset-setup)
4. [Running the Project](#running-the-project)
5. [Troubleshooting](#troubleshooting)

## System Requirements

### Minimum Requirements
- **Operating System**: Windows, macOS, or Linux
- **Python Version**: 3.7 or higher
- **RAM**: 4GB (8GB recommended)
- **Storage**: 2GB free space for dataset and models

### Recommended Setup
- **Python**: 3.9 or 3.10
- **RAM**: 16GB or more
- **SSD**: For faster data processing

## Installation Steps

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/fake-news-alert-prediction.git
cd fake-news-alert-prediction
```

### Step 2: Create a Virtual Environment

#### On Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

#### On macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Upgrade pip and Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Download NLTK Data

Launch Python and run:

```python
python -c "import nltk; nltk.download('stopwords')"
```

Or in Python interpreter:
```python
import nltk
nltk.download('stopwords')
```

## Dataset Setup

### Option 1: Using Kaggle Dataset (Recommended)

1. Visit [Kaggle - Fake News Detection](https://www.kaggle.com/datasets/mdferozahmedafm/fake-news-detection)
2. Download the dataset (requires Kaggle account)
3. Extract the CSV file
4. Place it in the project directory as `fake_news.csv`

### Option 2: Using Sample Data

The notebook includes sample data for testing:
```python
# This is already in the notebook
import io
data = '''id,title,author,text,label
...'''
news_dataset = pd.read_csv(io.StringIO(data))
```

### Data Format

Ensure your CSV has these columns:
```
id,title,author,text,label
1,Article Title,Author Name,Article text content,0
2,Another Title,Different Author,More content here,1
```

- **id**: Unique identifier (integer)
- **title**: Article title (string)
- **author**: Author name (string)
- **text**: Article content (string)
- **label**: 0 (Real) or 1 (Fake) (integer)

## Running the Project

### Option 1: Jupyter Notebook (Recommended for Learning)

```bash
jupyter notebook fake_news_alert_predict.ipynb
```

Then:
1. Click on the notebook cell
2. Press `Shift + Enter` to run each cell
3. Follow the output and visualizations

### Option 2: Command Line

```python
# Create a Python script to run the analysis
python your_script.py
```

### Expected Output

After running all cells, you should see:
1. Dataset shape and preview
2. Data preprocessing results
3. Model training progress
4. Accuracy scores and metrics
5. Sample predictions

## Troubleshooting

### Issue 1: ModuleNotFoundError

**Problem**: `ModuleNotFoundError: No module named 'nltk'`

**Solution**:
```bash
pip install nltk
# Then download stopwords
python -c "import nltk; nltk.download('stopwords')"
```

### Issue 2: CSV File Not Found

**Problem**: `FileNotFoundError: [Errno 2] No such file or directory: 'fake_news.csv'`

**Solutions**:
- Verify the file is in the correct directory
- Use the sample data provided in the notebook
- Download the dataset from Kaggle

### Issue 3: Out of Memory

**Problem**: `MemoryError` or system slows down

**Solutions**:
- Reduce dataset size (use first N rows)
- Close other applications
- Increase virtual memory/swap space
- Use data sampling for initial testing

### Issue 4: Slow Performance

**Problem**: Takes very long to run

**Solutions**:
- Use a smaller subset of data first
- Install faster sklearn with: `pip install scikit-learn-intelex`
- Use a machine with more RAM
- Consider using GPU acceleration for deep learning

### Issue 5: Virtual Environment Issues

**Problem**: Python not found in virtual environment

**Solutions**:
```bash
# Deactivate and reactivate
deactivate
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows
```

### Issue 6: Jupyter Not Starting

**Problem**: `jupyter: command not found`

**Solutions**:
```bash
pip install jupyter
jupyter notebook --version
```

## Verifying Installation

Run this Python script to verify all dependencies:

```python
#!/usr/bin/env python
import sys

dependencies = {
    'pandas': '1.3.0',
    'numpy': '1.21.0',
    'nltk': '3.6.4',
    'sklearn': '1.0.0',
    'jupyter': '1.0.0'
}

print(f"Python version: {sys.version}")
print("\nChecking dependencies:")

for package, min_version in dependencies.items():
    try:
        module = __import__(package)
        version = getattr(module, '__version__', 'Unknown')
        print(f"✓ {package}: {version}")
    except ImportError:
        print(f"✗ {package}: NOT INSTALLED")

print("\nSetup verification complete!")
```

## Next Steps

1. **Explore the Data**: Start with data exploration cells
2. **Understand Preprocessing**: Learn about stemming and stopwords
3. **Train the Model**: Run model training cells
4. **Make Predictions**: Test the model with new data
5. **Experiment**: Try different models and parameters

## Additional Resources

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [NLTK Documentation](https://www.nltk.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Jupyter Documentation](https://jupyter.org/)

## Getting Help

- Check existing GitHub issues
- Create a new issue with detailed error messages
- Include Python version, OS, and error traceback

## Environment Variables (Optional)

Add these to `.env` file if needed:
```
PYTHONUNBUFFERED=1
JUPYTER_ENABLE_LAB=yes
```

---

**Happy Learning!** 🎓
