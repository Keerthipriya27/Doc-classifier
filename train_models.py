import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# 1. Loads the training_data.csv
df = pd.read_csv('data/training_data.csv')

# Use 'label' instead of 'category' based on previous error
target_col = 'label'

# 2. Shows data summary statistics
print('--- Data Summary Statistics ---')
print(df.describe(include='all'))
print('\nClass Distribution:')
print(df[target_col].value_counts())

# Preprocessing
X = df['text']
y = df[target_col]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 3. Trains all 3 models
models = {
    'naive_bayes': MultinomialNB(),
    'svm': SVC(kernel='linear', probability=True),
    'random_forest': RandomForestClassifier(n_estimators=100)
}

results = {}

print('\n--- Training and Evaluation ---')
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {
        'model': model,
        'accuracy': acc,
        'y_pred': y_pred
    }
    print(f'{name} Accuracy: {acc:.4f}')

# 4. Compares their performance
best_model_name = max(results, key=lambda x: results[x]['accuracy'])
print(f'\nBest Model: {best_model_name}')

# 5. Shows the best model's confusion matrix and classification report
best_results = results[best_model_name]
print(f'\n--- Metrics for {best_model_name} ---')
print('\nConfusion Matrix:')
print(confusion_matrix(y_test, best_results['y_pred']))
print('\nClassification Report:')
print(classification_report(y_test, best_results['y_pred']))

# 6. Saves the best model
joblib.dump(best_results['model'], 'best_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print(f'\nBest model ({best_model_name}) and vectorizer saved.')
