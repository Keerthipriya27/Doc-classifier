"""
Text preprocessing utilities for document classification.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


class TextPreprocessor:
    """Handles text preprocessing for document classification."""
    
    def __init__(self, remove_stopwords=True, lemmatize=True):
        """
        Initialize the preprocessor.
        
        Args:
            remove_stopwords (bool): Whether to remove English stopwords
            lemmatize (bool): Whether to lemmatize words
        """
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """Remove special characters, lowercase, etc."""
        # Convert to lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text):
        """Split text into tokens."""
        return word_tokenize(text)
    
    def remove_stop_words(self, tokens):
        """Remove common English stopwords."""
        if not self.remove_stopwords:
            return tokens
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize_tokens(self, tokens):
        """Lemmatize words to their base form."""
        if not self.lemmatize:
            return tokens
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text):
        """
        Full preprocessing pipeline.
        
        Args:
            text (str): Raw text to preprocess
            
        Returns:
            str: Preprocessed text (space-separated tokens)
        """
        # Clean text
        text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove stopwords
        tokens = self.remove_stop_words(tokens)
        
        # Lemmatize
        tokens = self.lemmatize_tokens(tokens)
        
        # Remove empty tokens
        tokens = [t for t in tokens if t]
        
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts):
        """
        Preprocess multiple texts at once.
        
        Args:
            texts (list): List of text strings
            
        Returns:
            list: List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]
