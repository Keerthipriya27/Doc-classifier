# Document Classifier

A comprehensive machine learning project for training and evaluating a document classifier using scikit-learn.

## Project Structure

```
doc_classifier/
├── data/                    # Training and test data
│   ├── training_data.csv   # Your training dataset
│   └── test_data.csv       # Test dataset
├── notebooks/              # Jupyter notebooks
│   └── classifier.ipynb    # Main training notebook
├── src/                    # Python utilities
│   ├── __init__.py
│   ├── preprocessor.py     # Text preprocessing
│   ├── trainer.py          # Model training
│   └── evaluator.py        # Model evaluation
├── models/                 # Saved trained models
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data

Create a CSV file at `data/training_data.csv` with the following structure:
- Column 1: `text` - The document content
- Column 2: `label` - The class/category label

Example:
```
text,label
"This is a positive review",positive
"This is a negative review",negative
```

### 3. Run the Classifier

Start Jupyter:
```bash
jupyter notebook
```

Then open `notebooks/classifier.ipynb` and run all cells.

## Features

- **Text Preprocessing**: Tokenization, lemmatization, stop word removal
- **Feature Extraction**: TF-IDF vectorization
- **Model Training**: Multiple classifiers (Naive Bayes, SVM, Random Forest)
- **Model Evaluation**: Precision, recall, F1-score, confusion matrix
- **Visualization**: Confusion matrices, feature importance, word clouds
- **Model Persistence**: Save and load trained models

## Workflow

1. Load and explore your training data
2. Preprocess documents (tokenization, normalization)
3. Extract features using TF-IDF
4. Train multiple classification models
5. Evaluate performance and compare results
6. Save the best model for future predictions

## Data Requirements

- **Minimum rows**: 50+ documents (more is better)
- **Format**: CSV with `text` and `label` columns
- **Quality**: Clean, representative data for best results

## Next Steps

1. Gather your document dataset
2. Place it in `data/training_data.csv`
3. Open and run the Jupyter notebook
4. Experiment with different preprocessing and model parameters
5. Export the trained model for production use

## License

MIT License
