"""
Simple Pipeline-Based Sentiment Analysis
=========================================
The easiest way to use the multilingual sentiment model.
Just 4 lines of code to get started!

Model: tabularisai/multilingual-sentiment-analysis
Supports: 23 languages
Classes: Very Negative, Negative, Neutral, Positive, Very Positive
"""

from transformers import pipeline


def analyze_sentiment_simple(text: str):
    """
    Analyze sentiment using the simple pipeline approach.
    
    Args:
        text (str): Input text in any of the 23 supported languages
        
    Returns:
        dict: Prediction result with label and score
    """
    # Load the classification pipeline with the specified model
    pipe = pipeline("text-classification", model="tabularisai/multilingual-sentiment-analysis")
    
    # Classify the text
    result = pipe(text)
    
    return result[0]


def analyze_multiple_texts(texts: list):
    """
    Analyze sentiment for multiple texts at once.
    
    Args:
        texts (list): List of text strings to analyze
        
    Returns:
        list: List of prediction results
    """
    pipe = pipeline("text-classification", model="tabularisai/multilingual-sentiment-analysis")
    results = pipe(texts)
    return results


if __name__ == "__main__":
    # Example 1: Single text analysis
    print("=" * 60)
    print("Example 1: Single Text Analysis")
    print("=" * 60)
    
    text = "I absolutely love this product! It's amazing and works perfectly."
    result = analyze_sentiment_simple(text)
    print(f"Text: {text}")
    print(f"Sentiment: {result['label']}")
    print(f"Confidence: {result['score']:.4f}")
    print()
    
    # Example 2: Multiple languages
    print("=" * 60)
    print("Example 2: Multilingual Analysis")
    print("=" * 60)
    
    multilingual_texts = [
        "I love this product!",  # English
        "¡Me encanta este producto!",  # Spanish
        "J'adore ce produit!",  # French
        "Ich liebe dieses Produkt!",  # German
        "这个产品太棒了！",  # Chinese
        "このプロダクトが大好きです！",  # Japanese
    ]
    
    results = analyze_multiple_texts(multilingual_texts)
    for text, result in zip(multilingual_texts, results):
        print(f"Text: {text}")
        print(f"Sentiment: {result['label']} (Score: {result['score']:.4f})")
        print()
    
    # Example 3: Different sentiment types
    print("=" * 60)
    print("Example 3: Various Sentiment Types")
    print("=" * 60)
    
    various_sentiments = [
        "This is the worst experience ever!",
        "I'm quite disappointed with the service.",
        "It's okay, nothing special.",
        "Pretty good overall, I enjoyed it.",
        "Absolutely fantastic! Best thing ever!",
    ]
    
    results = analyze_multiple_texts(various_sentiments)
    for text, result in zip(various_sentiments, results):
        print(f"Text: {text}")
        print(f"Sentiment: {result['label']} (Score: {result['score']:.4f})")
        print()
