# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Prepare Your Data

Create a CSV file at `data/training_data.csv` with columns: `text` and `label`

**Example:**
```csv
text,label
"This is a positive review",positive
"This is a negative review",negative
```

See `data/README.md` for detailed format specifications.

### Step 3: Run the Classifier

```bash
jupyter notebook
```

Open `notebooks/classifier.ipynb` and run all cells.

---

## 📊 What You'll Get

The notebook includes:

- ✓ Data exploration and visualization
- ✓ Text preprocessing pipeline
- ✓ Training of 3 different models (Naive Bayes, SVM, Random Forest)
- ✓ Model comparison and evaluation
- ✓ Confusion matrix and classification metrics
- ✓ Feature importance analysis
- ✓ Predictions on new documents
- ✓ Model saving for later use

---

## 📂 Project Structure

```
doc_classifier/
├── data/                    # Your training data
│   ├── training_data.csv   # Add your data here
│   └── README.md           # Data format guide
├── notebooks/
│   └── classifier.ipynb    # Main training notebook
├── src/                    # Reusable components
│   ├── preprocessor.py     # Text preprocessing
│   ├── trainer.py          # Model training
│   └── evaluator.py        # Model evaluation
├── models/                 # Saved trained models
├── requirements.txt        # Dependencies
└── README.md              # Full documentation
```

---

## 🔧 Customization

### Adjust Preprocessing
Edit `src/preprocessor.py` to:
- Change tokenization strategy
- Add custom stop words
- Modify lemmatization settings

### Try Different Models
In the notebook, experiment with:
- `'naive_bayes'` - Fast, good baseline
- `'svm'` - Better for complex patterns
- `'random_forest'` - Handles non-linear relationships

### Tune Hyperparameters
Modify in `DocumentClassifierTrainer.__init__()`:
- `max_features` - Number of TF-IDF features
- `min_df` - Minimum document frequency
- `max_df` - Maximum document frequency

---

## 💡 Tips for Best Results

1. **More Data = Better Results**
   - Aim for 100+ documents per class if possible
   - Quality matters more than quantity

2. **Balanced Classes**
   - Try to have similar number of examples per class
   - Imbalanced data can hurt performance

3. **Data Quality**
   - Remove duplicates
   - Fix spelling and grammar issues
   - Keep data representative of real-world use

4. **Experiment**
   - Try different preprocessing options
   - Compare model performance
   - Tune hyperparameters based on validation results

---

## 🚢 Deploy Your Model

Once you've trained a good model, use it with:

```python
import joblib
from src.preprocessor import TextPreprocessor

# Load model and preprocessor
model = joblib.load('models/best_classifier.pkl')
preprocessor = TextPreprocessor()

# Make prediction
text = "Your document here"
processed = preprocessor.preprocess(text)
prediction = model.predict([processed])
print(f"Classification: {prediction[0]}")
```

---

## 📚 Learn More

- [scikit-learn Documentation](https://scikit-learn.org/)
- [NLTK Documentation](https://www.nltk.org/)
- [TF-IDF Explained](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)

---

## ❓ Troubleshooting

### "File not found" error
- Make sure your data file is at `data/training_data.csv`
- Check that column names are exactly `text` and `label`

### Low accuracy
- Add more training data
- Try different preprocessing options
- Experiment with different models
- Check if classes are balanced

### ImportError
- Run `pip install -r requirements.txt` again
- Make sure you're using the correct Python environment

---

Happy classifying! 🎉
