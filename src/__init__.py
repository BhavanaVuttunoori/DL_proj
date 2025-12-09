"""
Multilingual Sentiment Analysis Package
========================================
A comprehensive toolkit for sentiment analysis across 23 languages.

Quick Start:
-----------
    from src.simple_pipeline import analyze_sentiment_simple
    
    result = analyze_sentiment_simple("I love this!")
    print(result)

For more examples, see:
- examples/
- notebooks/interactive_demo.ipynb
- docs/getting_started.md
"""

__version__ = "1.0.0"
__author__ = "Sentiment Analysis Team"
__model__ = "tabularisai/multilingual-sentiment-analysis"
__languages__ = 23
__classes__ = 5

# Sentiment label mapping
SENTIMENT_MAP = {
    0: "Very Negative",
    1: "Negative",
    2: "Neutral",
    3: "Positive",
    4: "Very Positive"
}

# Supported languages
SUPPORTED_LANGUAGES = [
    "English", "Chinese", "Spanish", "Hindi", "Arabic",
    "Bengali", "Portuguese", "Russian", "Japanese", "German",
    "Malay", "Telugu", "Vietnamese", "Korean", "French",
    "Turkish", "Italian", "Polish", "Ukrainian", "Tagalog",
    "Dutch", "Swiss German", "Swahili"
]

__all__ = [
    'SENTIMENT_MAP',
    'SUPPORTED_LANGUAGES',
]
