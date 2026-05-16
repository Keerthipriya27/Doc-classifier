"""
Model evaluation utilities for document classification.
"""

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)
import numpy as np


class ModelEvaluator:
    """Handles evaluation of classification models."""
    
    @staticmethod
    def evaluate(y_true, y_pred):
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            
        Returns:
            dict: Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        return metrics
    
    @staticmethod
    def get_classification_report(y_true, y_pred, target_names=None):
        """
        Get detailed classification report.
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            target_names (list): Names of target classes
            
        Returns:
            str: Classification report
        """
        return classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    
    @staticmethod
    def get_confusion_matrix(y_true, y_pred):
        """
        Get confusion matrix.
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            
        Returns:
            array: Confusion matrix
        """
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def cross_validate_scores(model, X, y, cv=5):
        """
        Compute cross-validation scores.
        
        Args:
            model: Sklearn model
            X (array): Features
            y (array): Labels
            cv (int): Number of folds
            
        Returns:
            dict: Cross-validation scores
        """
        from sklearn.model_selection import cross_validate
        
        scoring = {
            'accuracy': 'accuracy',
            'precision': 'precision_weighted',
            'recall': 'recall_weighted',
            'f1': 'f1_weighted'
        }
        
        cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring)
        
        return {
            'accuracy': cv_results['test_accuracy'].mean(),
            'accuracy_std': cv_results['test_accuracy'].std(),
            'precision': cv_results['test_precision'].mean(),
            'precision_std': cv_results['test_precision'].std(),
            'recall': cv_results['test_recall'].mean(),
            'recall_std': cv_results['test_recall'].std(),
            'f1': cv_results['test_f1'].mean(),
            'f1_std': cv_results['test_f1'].std(),
        }
    
    @staticmethod
    def print_metrics(metrics, title="Evaluation Metrics"):
        """
        Pretty print evaluation metrics.
        
        Args:
            metrics (dict): Dictionary of metrics
            title (str): Title for the output
        """
        print(f"\n{'='*50}")
        print(f"{title:^50}")
        print(f"{'='*50}")
        for key, value in metrics.items():
            if 'std' in key:
                print(f"  {key:.<30} ±{value:.4f}")
            else:
                print(f"  {key:.<30} {value:.4f}")
        print(f"{'='*50}\n")
