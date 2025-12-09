"""
Batch Processing for Large Datasets
====================================
Efficiently process large datasets with the sentiment model.
Includes CSV/JSON support, progress tracking, and result export.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import json
from tqdm import tqdm
from typing import List, Dict, Optional
import time
from pathlib import Path


class BatchSentimentProcessor:
    """
    Process large datasets efficiently with batch processing.
    """
    
    SENTIMENT_MAP = {
        0: "Very Negative",
        1: "Negative",
        2: "Neutral",
        3: "Positive",
        4: "Very Positive"
    }
    
    def __init__(self, model_name: str = "tabularisai/multilingual-sentiment-analysis", batch_size: int = 32):
        """
        Initialize the batch processor.
        
        Args:
            model_name: HuggingFace model identifier
            batch_size: Number of texts to process at once
        """
        self.model_name = model_name
        self.batch_size = batch_size
        
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded on device: {self.device}")
    
    def process_batch(self, texts: List[str]) -> List[Dict]:
        """
        Process a batch of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of prediction dictionaries
        """
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_classes = torch.argmax(probabilities, dim=-1).cpu().tolist()
        
        results = []
        for idx, pred_class in enumerate(predicted_classes):
            results.append({
                'text': texts[idx],
                'sentiment': self.SENTIMENT_MAP[pred_class],
                'sentiment_id': pred_class,
                'confidence': probabilities[idx][pred_class].item()
            })
        
        return results
    
    def process_texts(self, texts: List[str], show_progress: bool = True) -> List[Dict]:
        """
        Process a list of texts with batch processing.
        
        Args:
            texts: List of text strings
            show_progress: Whether to show progress bar
            
        Returns:
            List of prediction dictionaries
        """
        all_results = []
        
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Processing batches", unit="batch")
        
        for i in iterator:
            batch = texts[i:i + self.batch_size]
            results = self.process_batch(batch)
            all_results.extend(results)
        
        return all_results
    
    def process_csv(self, 
                    input_path: str, 
                    text_column: str, 
                    output_path: Optional[str] = None) -> pd.DataFrame:
        """
        Process texts from a CSV file.
        
        Args:
            input_path: Path to input CSV file
            text_column: Name of the column containing text
            output_path: Path to save results (optional)
            
        Returns:
            DataFrame with results
        """
        print(f"Loading CSV from: {input_path}")
        df = pd.read_csv(input_path)
        
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found. Available: {df.columns.tolist()}")
        
        texts = df[text_column].astype(str).tolist()
        print(f"Processing {len(texts)} texts...")
        
        start_time = time.time()
        results = self.process_texts(texts)
        elapsed_time = time.time() - start_time
        
        # Add results to dataframe
        df['sentiment'] = [r['sentiment'] for r in results]
        df['sentiment_id'] = [r['sentiment_id'] for r in results]
        df['confidence'] = [r['confidence'] for r in results]
        
        # Save if output path provided
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Results saved to: {output_path}")
        
        print(f"\nProcessing complete!")
        print(f"Total texts: {len(texts)}")
        print(f"Time elapsed: {elapsed_time:.2f} seconds")
        print(f"Texts/second: {len(texts)/elapsed_time:.2f}")
        
        return df
    
    def process_json(self,
                     input_path: str,
                     text_key: str,
                     output_path: Optional[str] = None) -> List[Dict]:
        """
        Process texts from a JSON file.
        
        Args:
            input_path: Path to input JSON file
            text_key: Key containing the text in each JSON object
            output_path: Path to save results (optional)
            
        Returns:
            List of result dictionaries
        """
        print(f"Loading JSON from: {input_path}")
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract texts
        if isinstance(data, list):
            texts = [item[text_key] for item in data if text_key in item]
        elif isinstance(data, dict):
            texts = [data[text_key]] if text_key in data else []
        else:
            raise ValueError("JSON must be a list or dictionary")
        
        print(f"Processing {len(texts)} texts...")
        
        start_time = time.time()
        results = self.process_texts(texts)
        elapsed_time = time.time() - start_time
        
        # Merge results with original data
        if isinstance(data, list):
            for i, item in enumerate(data):
                if i < len(results):
                    item['sentiment_analysis'] = {
                        'sentiment': results[i]['sentiment'],
                        'sentiment_id': results[i]['sentiment_id'],
                        'confidence': results[i]['confidence']
                    }
        
        # Save if output path provided
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"Results saved to: {output_path}")
        
        print(f"\nProcessing complete!")
        print(f"Total texts: {len(texts)}")
        print(f"Time elapsed: {elapsed_time:.2f} seconds")
        print(f"Texts/second: {len(texts)/elapsed_time:.2f}")
        
        return data
    
    def generate_report(self, results: List[Dict]) -> Dict:
        """
        Generate a statistical report from results.
        
        Args:
            results: List of prediction dictionaries
            
        Returns:
            Report dictionary with statistics
        """
        sentiment_counts = {}
        confidences = []
        
        for result in results:
            sentiment = result['sentiment']
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            confidences.append(result['confidence'])
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        report = {
            'total_texts': len(results),
            'sentiment_distribution': sentiment_counts,
            'sentiment_percentages': {
                k: (v / len(results) * 100) for k, v in sentiment_counts.items()
            },
            'average_confidence': avg_confidence,
            'min_confidence': min(confidences) if confidences else 0,
            'max_confidence': max(confidences) if confidences else 0,
        }
        
        return report


def main():
    """
    Demonstration of batch processing.
    """
    processor = BatchSentimentProcessor(batch_size=32)
    
    # Example 1: Process a list of texts
    print("\n" + "=" * 70)
    print("Example 1: Batch Processing Text List")
    print("=" * 70)
    
    texts = [
        "I love this product!",
        "This is terrible.",
        "It's okay, nothing special.",
        "Absolutely amazing experience!",
        "Very disappointing quality.",
    ] * 10  # 50 texts
    
    results = processor.process_texts(texts)
    report = processor.generate_report(results)
    
    print("\nReport:")
    print(f"Total texts processed: {report['total_texts']}")
    print(f"Average confidence: {report['average_confidence']:.4f}")
    print("\nSentiment Distribution:")
    for sentiment, percentage in report['sentiment_percentages'].items():
        count = report['sentiment_distribution'][sentiment]
        print(f"  {sentiment:15s}: {count:3d} ({percentage:5.1f}%)")
    
    # Example 2: Create and process a sample CSV
    print("\n" + "=" * 70)
    print("Example 2: CSV Processing")
    print("=" * 70)
    
    # Create sample CSV
    sample_data = pd.DataFrame({
        'id': range(1, 21),
        'review': [
            "Amazing product, highly recommend!",
            "Worst purchase ever.",
            "It's alright, does the job.",
            "Fantastic quality and fast shipping!",
            "Very poor customer service.",
            "Decent for the price.",
            "Absolutely love it!",
            "Complete waste of money.",
            "Pretty good overall.",
            "Not what I expected.",
        ] * 2,
        'rating': [5, 1, 3, 5, 2, 3, 5, 1, 4, 2] * 2
    })
    
    sample_csv_path = "../../data/sample_reviews.csv"
    output_csv_path = "../../data/sample_reviews_analyzed.csv"
    
    # Create data directory if it doesn't exist
    Path("../../data").mkdir(parents=True, exist_ok=True)
    
    sample_data.to_csv(sample_csv_path, index=False)
    print(f"Created sample CSV: {sample_csv_path}")
    
    # Process CSV
    df_results = processor.process_csv(sample_csv_path, text_column='review', output_path=output_csv_path)
    
    print("\nFirst 5 results:")
    print(df_results[['review', 'sentiment', 'confidence']].head())
    
    # Example 3: Process multilingual texts
    print("\n" + "=" * 70)
    print("Example 3: Multilingual Batch Processing")
    print("=" * 70)
    
    multilingual_texts = [
        "I love this!",
        "¡Me encanta esto!",
        "J'adore ça!",
        "Ich liebe das!",
        "我喜欢这个！",
        "これが大好きです！",
        "Я люблю это!",
        "أحب هذا!",
    ] * 5  # 40 texts
    
    results = processor.process_texts(multilingual_texts)
    report = processor.generate_report(results)
    
    print("\nMultilingual Report:")
    print(f"Total texts: {report['total_texts']}")
    print(f"Average confidence: {report['average_confidence']:.4f}")
    print("\nSentiment Distribution:")
    for sentiment, count in report['sentiment_distribution'].items():
        percentage = report['sentiment_percentages'][sentiment]
        print(f"  {sentiment:15s}: {count:3d} ({percentage:5.1f}%)")


if __name__ == "__main__":
    main()
