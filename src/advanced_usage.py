"""
Advanced Sentiment Analysis Implementation
==========================================
Full control over the model with manual implementation.
Access to probabilities, batch processing, and custom configurations.

Model: tabularisai/multilingual-sentiment-analysis
Base: distilbert-base-multilingual-cased
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
from typing import List, Dict, Union


class MultilingualSentimentAnalyzer:
    """
    Advanced sentiment analyzer with full control over inference.
    """
    
    # Sentiment label mapping
    SENTIMENT_MAP = {
        0: "Very Negative",
        1: "Negative",
        2: "Neutral",
        3: "Positive",
        4: "Very Positive"
    }
    
    def __init__(self, model_name: str = "tabularisai/multilingual-sentiment-analysis"):
        """
        Initialize the sentiment analyzer.
        
        Args:
            model_name (str): HuggingFace model identifier
        """
        print(f"Loading model: {model_name}")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()  # Set to evaluation mode
        print("Model loaded successfully!")
    
    def predict_sentiment(self, texts: Union[str, List[str]], return_probabilities: bool = False) -> List[Dict]:
        """
        Predict sentiment for one or more texts.
        
        Args:
            texts: Single text string or list of texts
            return_probabilities: If True, return probabilities for all classes
            
        Returns:
            List of prediction dictionaries
        """
        # Ensure texts is a list
        if isinstance(texts, str):
            texts = [texts]
        
        # Tokenize inputs
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Convert logits to probabilities
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Get predictions
        predicted_classes = torch.argmax(probabilities, dim=-1).tolist()
        
        # Prepare results
        results = []
        for idx, pred_class in enumerate(predicted_classes):
            result = {
                'text': texts[idx],
                'label': self.SENTIMENT_MAP[pred_class],
                'label_id': pred_class,
                'confidence': probabilities[idx][pred_class].item()
            }
            
            if return_probabilities:
                result['all_probabilities'] = {
                    self.SENTIMENT_MAP[i]: probabilities[idx][i].item()
                    for i in range(len(self.SENTIMENT_MAP))
                }
            
            results.append(result)
        
        return results
    
    def predict_single(self, text: str, return_probabilities: bool = False) -> Dict:
        """
        Predict sentiment for a single text.
        
        Args:
            text: Input text string
            return_probabilities: If True, return probabilities for all classes
            
        Returns:
            Prediction dictionary
        """
        return self.predict_sentiment(text, return_probabilities)[0]
    
    def batch_predict(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        """
        Predict sentiment for large lists of texts in batches.
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once
            
        Returns:
            List of prediction dictionaries
        """
        all_results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results = self.predict_sentiment(batch)
            all_results.extend(results)
        
        return all_results
    
    def analyze_with_threshold(self, text: str, confidence_threshold: float = 0.7) -> Dict:
        """
        Analyze sentiment and flag low-confidence predictions.
        
        Args:
            text: Input text
            confidence_threshold: Minimum confidence to accept prediction
            
        Returns:
            Prediction dictionary with confidence flag
        """
        result = self.predict_single(text, return_probabilities=True)
        result['high_confidence'] = result['confidence'] >= confidence_threshold
        
        if not result['high_confidence']:
            result['warning'] = f"Low confidence ({result['confidence']:.2f} < {confidence_threshold})"
        
        return result


def main():
    """
    Demonstration of advanced usage.
    """
    # Initialize analyzer
    analyzer = MultilingualSentimentAnalyzer()
    
    # Example 1: Single prediction with probabilities
    print("\n" + "=" * 70)
    print("Example 1: Single Prediction with All Probabilities")
    print("=" * 70)
    
    text = "This restaurant has amazing food and excellent service!"
    result = analyzer.predict_single(text, return_probabilities=True)
    
    print(f"\nText: {result['text']}")
    print(f"Predicted Sentiment: {result['label']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print("\nAll Probabilities:")
    for label, prob in result['all_probabilities'].items():
        print(f"  {label:15s}: {prob:.4f} {'█' * int(prob * 50)}")
    
    # Example 2: Batch prediction
    print("\n" + "=" * 70)
    print("Example 2: Batch Prediction (Multiple Texts)")
    print("=" * 70)
    
    texts = [
        "I absolutely love the new design of this app!",
        "The customer service was disappointing.",
        "The weather is fine, nothing special.",
        "这家餐厅的菜味道非常棒！",  # Chinese
        "El servicio fue terrible y muy lento.",  # Spanish
    ]
    
    results = analyzer.predict_sentiment(texts)
    for result in results:
        print(f"\nText: {result['text']}")
        print(f"Sentiment: {result['label']} (Confidence: {result['confidence']:.4f})")
    
    # Example 3: Threshold-based analysis
    print("\n" + "=" * 70)
    print("Example 3: Threshold-Based Analysis")
    print("=" * 70)
    
    uncertain_texts = [
        "It's okay, I guess.",
        "Not sure how I feel about this.",
        "This is absolutely incredible!",
    ]
    
    for text in uncertain_texts:
        result = analyzer.analyze_with_threshold(text, confidence_threshold=0.75)
        print(f"\nText: {text}")
        print(f"Sentiment: {result['label']} (Confidence: {result['confidence']:.4f})")
        print(f"High Confidence: {result['high_confidence']}")
        if 'warning' in result:
            print(f"⚠️  {result['warning']}")
    
    # Example 4: Large batch processing
    print("\n" + "=" * 70)
    print("Example 4: Large Batch Processing")
    print("=" * 70)
    
    # Simulate large dataset
    large_dataset = [
        f"This is review number {i} and I think it's great!" if i % 2 == 0
        else f"Review {i}: Not impressed at all."
        for i in range(100)
    ]
    
    print(f"Processing {len(large_dataset)} reviews...")
    results = analyzer.batch_predict(large_dataset, batch_size=32)
    
    # Analyze results
    sentiment_counts = {}
    for result in results:
        label = result['label']
        sentiment_counts[label] = sentiment_counts.get(label, 0) + 1
    
    print("\nSentiment Distribution:")
    for label, count in sorted(sentiment_counts.items()):
        percentage = (count / len(results)) * 100
        print(f"  {label:15s}: {count:3d} ({percentage:5.1f}%)")


if __name__ == "__main__":
    main()
