"""
API Client for Hosted Sentiment Analysis
=========================================
Interact with the Tabularis.AI hosted sentiment API.

API Endpoint: https://api.tabularis.ai/
"""

import requests
import json
from typing import Union, List, Dict, Optional
import time


class SentimentAPIClient:
    """
    Client for the Tabularis.AI hosted sentiment analysis API.
    """
    
    def __init__(self, api_url: str = "https://api.tabularis.ai/"):
        """
        Initialize the API client.
        
        Args:
            api_url: Base URL for the API
        """
        self.api_url = api_url
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json"
        })
    
    def analyze(self, 
                text: str, 
                return_all_scores: bool = False,
                timeout: int = 30) -> Dict:
        """
        Analyze sentiment for a single text.
        
        Args:
            text: Input text string
            return_all_scores: If True, return probabilities for all classes
            timeout: Request timeout in seconds
            
        Returns:
            API response dictionary
        """
        payload = {
            "text": text,
            "return_all_scores": return_all_scores
        }
        
        try:
            response = self.session.post(
                self.api_url,
                json=payload,
                timeout=timeout
            )
            response.raise_for_status()
            return response.json()
        
        except requests.exceptions.Timeout:
            return {"error": "Request timed out"}
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}
    
    def analyze_batch(self,
                      texts: List[str],
                      return_all_scores: bool = False,
                      delay: float = 0.1) -> List[Dict]:
        """
        Analyze sentiment for multiple texts.
        
        Args:
            texts: List of text strings
            return_all_scores: If True, return probabilities for all classes
            delay: Delay between requests in seconds (rate limiting)
            
        Returns:
            List of API response dictionaries
        """
        results = []
        
        for i, text in enumerate(texts):
            print(f"Processing {i+1}/{len(texts)}...", end='\r')
            result = self.analyze(text, return_all_scores)
            results.append(result)
            
            # Rate limiting
            if i < len(texts) - 1:
                time.sleep(delay)
        
        print(f"Completed {len(texts)} requests.")
        return results
    
    def analyze_with_retry(self,
                          text: str,
                          return_all_scores: bool = False,
                          max_retries: int = 3,
                          retry_delay: float = 1.0) -> Dict:
        """
        Analyze sentiment with automatic retry on failure.
        
        Args:
            text: Input text string
            return_all_scores: If True, return probabilities for all classes
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
            
        Returns:
            API response dictionary
        """
        for attempt in range(max_retries):
            result = self.analyze(text, return_all_scores)
            
            if "error" not in result:
                return result
            
            if attempt < max_retries - 1:
                print(f"Attempt {attempt + 1} failed. Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
        
        return {"error": f"Failed after {max_retries} attempts"}


def main():
    """
    Demonstration of API client usage.
    """
    print("=" * 70)
    print("Tabularis.AI Sentiment Analysis API Client")
    print("=" * 70)
    
    client = SentimentAPIClient()
    
    # Example 1: Single text analysis
    print("\n" + "=" * 70)
    print("Example 1: Single Text Analysis")
    print("=" * 70)
    
    text = "I love the design"
    print(f"\nText: {text}")
    
    result = client.analyze(text, return_all_scores=False)
    print(f"Result: {json.dumps(result, indent=2)}")
    
    # Example 2: Analysis with all scores
    print("\n" + "=" * 70)
    print("Example 2: Analysis with All Scores")
    print("=" * 70)
    
    text = "This product is amazing and works perfectly!"
    print(f"\nText: {text}")
    
    result = client.analyze(text, return_all_scores=True)
    print(f"Result: {json.dumps(result, indent=2)}")
    
    # Example 3: Batch analysis
    print("\n" + "=" * 70)
    print("Example 3: Batch Analysis")
    print("=" * 70)
    
    texts = [
        "Excellent service!",
        "Very disappointing experience.",
        "It's okay, nothing special.",
        "Absolutely fantastic!",
        "Poor quality product.",
    ]
    
    print(f"\nAnalyzing {len(texts)} texts...")
    results = client.analyze_batch(texts, return_all_scores=False, delay=0.2)
    
    print("\nResults:")
    for text, result in zip(texts, results):
        if "error" not in result:
            print(f"\nText: {text}")
            print(f"Sentiment: {result}")
        else:
            print(f"\nText: {text}")
            print(f"Error: {result['error']}")
    
    # Example 4: Multilingual analysis
    print("\n" + "=" * 70)
    print("Example 4: Multilingual Analysis")
    print("=" * 70)
    
    multilingual_texts = [
        "I love this!",  # English
        "¡Me encanta!",  # Spanish
        "J'adore ça!",  # French
        "Ich liebe es!",  # German
        "我喜欢这个！",  # Chinese
    ]
    
    print(f"\nAnalyzing {len(multilingual_texts)} multilingual texts...")
    results = client.analyze_batch(multilingual_texts, return_all_scores=False, delay=0.2)
    
    print("\nResults:")
    for text, result in zip(multilingual_texts, results):
        if "error" not in result:
            print(f"Text: {text:25s} → {result}")
    
    # Example 5: Retry mechanism
    print("\n" + "=" * 70)
    print("Example 5: Analysis with Retry")
    print("=" * 70)
    
    text = "This is a test with automatic retry"
    print(f"\nText: {text}")
    
    result = client.analyze_with_retry(text, max_retries=3, retry_delay=1.0)
    print(f"Result: {json.dumps(result, indent=2)}")


if __name__ == "__main__":
    main()
