# Document Classifier - Data Format Guide

## Expected CSV Format

Your training data should be in CSV format with the following columns:

### Required Columns

1. **text** (string): The document content to be classified
   - Can be any length of text
   - Support for natural language
   - Special characters are handled during preprocessing

2. **label** (string): The class/category label
   - Must be consistent across documents
   - Example labels: "positive", "negative", "spam", "ham"
   - Can have multiple classes

## Example Data

```csv
text,label
"This is a positive review",positive
"This is a negative review",negative
"Neutral content here",neutral
```

## Data Requirements

- **Minimum size**: 50+ documents (more is better)
- **Class balance**: Try to have balanced classes for best results
- **Quality**: Clean, representative data

## Tips for Better Results

1. **More Data**: The more documents, the better the classifier
2. **Balanced Classes**: Try to have similar number of documents per class
3. **Clean Data**: Remove duplicates and irrelevant documents
4. **Representative**: Ensure data represents real-world use cases
5. **Text Quality**: Use clean, properly formatted text

## Example: Multi-class Classification

For sentiment analysis with more classes:

```csv
text,label
"Excellent product!",very_positive
"Good quality",positive
"Average item",neutral
"Poor quality",negative
"Terrible, don't buy",very_negative
```

## Using Your Own Data

1. Create a CSV file with `text` and `label` columns
2. Place it at `data/training_data.csv`
3. Run the Jupyter notebook
4. The classifier will automatically handle preprocessing and training

## Sample Data Included

A small sample dataset (`training_data.csv`) is included with this project for testing purposes.
