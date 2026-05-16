"""
Model training utilities for document classification.
"""

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


class DocumentClassifierTrainer:
    """Handles training of document classification models."""
    
    def __init__(self, max_features=5000, min_df=2, max_df=0.8):
        """
        Initialize the trainer.
        
        Args:
            max_features (int): Maximum number of features in TF-IDF
            min_df (int): Minimum document frequency
            max_df (float): Maximum document frequency
        """
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = None
        self.model = None
        self.pipeline = None
    
    def create_pipeline(self, model_type='naive_bayes'):
        """
        Create a preprocessing and classification pipeline.
        
        Args:
            model_type (str): Type of classifier
                - 'naive_bayes': Multinomial Naive Bayes
                - 'svm': Support Vector Machine
                - 'random_forest': Random Forest
                
        Returns:
            Pipeline: Sklearn pipeline
        """
        # TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=(1, 2),  # Unigrams and bigrams
            sublinear_tf=True
        )
        
        # Choose classifier
        if model_type == 'naive_bayes':
            classifier = MultinomialNB(alpha=1.0)
        elif model_type == 'svm':
            classifier = LinearSVC(max_iter=2000, random_state=42)
        elif model_type == 'random_forest':
            classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Create pipeline
        pipeline = Pipeline([
            ('tfidf', vectorizer),
            ('classifier', classifier)
        ])
        
        self.pipeline = pipeline
        self.vectorizer = vectorizer
        self.model = classifier
        
        return pipeline
    
    def train(self, X_train, y_train, model_type='naive_bayes'):
        """
        Train the classifier.
        
        Args:
            X_train (list or array): Training documents
            y_train (list or array): Training labels
            model_type (str): Type of classifier
            
        Returns:
            Pipeline: Trained pipeline
        """
        # Create pipeline
        pipeline = self.create_pipeline(model_type)
        
        # Train
        pipeline.fit(X_train, y_train)
        
        return pipeline
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X (list or array): Documents to classify
            
        Returns:
            array: Predicted labels
        """
        if self.pipeline is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.pipeline.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X (list or array): Documents to classify
            
        Returns:
            array: Prediction probabilities
        """
        if self.pipeline is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Check if model supports predict_proba
        if not hasattr(self.pipeline.named_steps['classifier'], 'predict_proba'):
            raise ValueError(f"Model {type(self.pipeline.named_steps['classifier']).__name__} doesn't support predict_proba")
        
        return self.pipeline.predict_proba(X)
    
    def save_model(self, filepath):
        """
        Save trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if self.pipeline is None:
            raise ValueError("No model to save. Train a model first.")
        joblib.dump(self.pipeline, filepath)
        print(f"Model saved to {filepath}")
    
    @staticmethod
    def load_model(filepath):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
            
        Returns:
            Pipeline: Loaded pipeline
        """
        pipeline = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return pipeline
