"""
Utility Functions for Sentiment Analysis
=========================================
Visualization, analysis, and helper functions.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Dict
from collections import Counter


def plot_sentiment_distribution(results: List[Dict], title: str = "Sentiment Distribution"):
    """
    Plot sentiment distribution as a bar chart.
    
    Args:
        results: List of prediction dictionaries
        title: Plot title
    """
    sentiments = [r['sentiment'] for r in results]
    sentiment_counts = Counter(sentiments)
    
    # Order sentiments logically
    sentiment_order = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
    ordered_counts = {s: sentiment_counts.get(s, 0) for s in sentiment_order}
    
    plt.figure(figsize=(10, 6))
    colors = ['#d62728', '#ff7f0e', '#7f7f7f', '#2ca02c', '#1f77b4']
    
    bars = plt.bar(ordered_counts.keys(), ordered_counts.values(), color=colors, alpha=0.7)
    plt.xlabel('Sentiment', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')
    
    plt.show()


def plot_confidence_distribution(results: List[Dict]):
    """
    Plot confidence score distribution as a histogram.
    
    Args:
        results: List of prediction dictionaries
    """
    confidences = [r['confidence'] for r in results]
    
    plt.figure(figsize=(10, 6))
    plt.hist(confidences, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Confidence Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Confidence Score Distribution', fontsize=14, fontweight='bold')
    plt.axvline(np.mean(confidences), color='red', linestyle='--', 
                label=f'Mean: {np.mean(confidences):.3f}')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_sentiment_confidence_boxplot(results: List[Dict]):
    """
    Plot confidence scores by sentiment as boxplots.
    
    Args:
        results: List of prediction dictionaries
    """
    df = pd.DataFrame(results)
    
    sentiment_order = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
    
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df, x='sentiment', y='confidence', order=sentiment_order, palette='Set2')
    plt.xlabel('Sentiment', fontsize=12)
    plt.ylabel('Confidence Score', fontsize=12)
    plt.title('Confidence Scores by Sentiment', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def plot_sentiment_heatmap(results: List[Dict]):
    """
    Plot sentiment probabilities as a heatmap (requires all_probabilities).
    
    Args:
        results: List of prediction dictionaries with 'all_probabilities' key
    """
    if 'all_probabilities' not in results[0]:
        print("Error: Results must contain 'all_probabilities' key")
        return
    
    sentiment_order = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
    
    # Create probability matrix
    prob_matrix = []
    for result in results:
        probs = [result['all_probabilities'].get(s, 0) for s in sentiment_order]
        prob_matrix.append(probs)
    
    prob_matrix = np.array(prob_matrix)
    
    plt.figure(figsize=(10, max(8, len(results) * 0.3)))
    sns.heatmap(prob_matrix, annot=True, fmt='.2f', cmap='YlOrRd', 
                xticklabels=sentiment_order, yticklabels=[f"Text {i+1}" for i in range(len(results))],
                cbar_kws={'label': 'Probability'})
    plt.xlabel('Sentiment', fontsize=12)
    plt.ylabel('Text', fontsize=12)
    plt.title('Sentiment Probability Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def generate_summary_stats(results: List[Dict]) -> Dict:
    """
    Generate comprehensive summary statistics.
    
    Args:
        results: List of prediction dictionaries
        
    Returns:
        Dictionary with summary statistics
    """
    sentiments = [r['sentiment'] for r in results]
    confidences = [r['confidence'] for r in results]
    sentiment_counts = Counter(sentiments)
    
    stats = {
        'total_predictions': len(results),
        'sentiment_distribution': dict(sentiment_counts),
        'sentiment_percentages': {
            k: (v / len(results) * 100) for k, v in sentiment_counts.items()
        },
        'confidence_stats': {
            'mean': np.mean(confidences),
            'median': np.median(confidences),
            'std': np.std(confidences),
            'min': np.min(confidences),
            'max': np.max(confidences),
            'q25': np.percentile(confidences, 25),
            'q75': np.percentile(confidences, 75),
        },
        'most_common_sentiment': sentiment_counts.most_common(1)[0][0],
        'least_common_sentiment': sentiment_counts.most_common()[-1][0],
    }
    
    return stats


def print_summary_report(results: List[Dict]):
    """
    Print a formatted summary report.
    
    Args:
        results: List of prediction dictionaries
    """
    stats = generate_summary_stats(results)
    
    print("=" * 70)
    print("SENTIMENT ANALYSIS SUMMARY REPORT")
    print("=" * 70)
    print(f"\nTotal Predictions: {stats['total_predictions']}")
    print(f"Most Common Sentiment: {stats['most_common_sentiment']}")
    print(f"Least Common Sentiment: {stats['least_common_sentiment']}")
    
    print("\n" + "-" * 70)
    print("SENTIMENT DISTRIBUTION")
    print("-" * 70)
    for sentiment, count in sorted(stats['sentiment_distribution'].items()):
        percentage = stats['sentiment_percentages'][sentiment]
        bar = "█" * int(percentage / 2)
        print(f"{sentiment:15s}: {count:4d} ({percentage:5.1f}%) {bar}")
    
    print("\n" + "-" * 70)
    print("CONFIDENCE STATISTICS")
    print("-" * 70)
    conf = stats['confidence_stats']
    print(f"Mean:       {conf['mean']:.4f}")
    print(f"Median:     {conf['median']:.4f}")
    print(f"Std Dev:    {conf['std']:.4f}")
    print(f"Min:        {conf['min']:.4f}")
    print(f"Max:        {conf['max']:.4f}")
    print(f"25th %ile:  {conf['q25']:.4f}")
    print(f"75th %ile:  {conf['q75']:.4f}")
    print("=" * 70)


def export_results_to_csv(results: List[Dict], output_path: str):
    """
    Export results to CSV file.
    
    Args:
        results: List of prediction dictionaries
        output_path: Path to output CSV file
    """
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"Results exported to: {output_path}")


def export_results_to_json(results: List[Dict], output_path: str):
    """
    Export results to JSON file.
    
    Args:
        results: List of prediction dictionaries
        output_path: Path to output JSON file
    """
    import json
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Results exported to: {output_path}")


def filter_by_sentiment(results: List[Dict], sentiment: str) -> List[Dict]:
    """
    Filter results by sentiment label.
    
    Args:
        results: List of prediction dictionaries
        sentiment: Sentiment label to filter by
        
    Returns:
        Filtered list of results
    """
    return [r for r in results if r['sentiment'] == sentiment]


def filter_by_confidence(results: List[Dict], min_confidence: float = 0.0, 
                        max_confidence: float = 1.0) -> List[Dict]:
    """
    Filter results by confidence range.
    
    Args:
        results: List of prediction dictionaries
        min_confidence: Minimum confidence threshold
        max_confidence: Maximum confidence threshold
        
    Returns:
        Filtered list of results
    """
    return [r for r in results if min_confidence <= r['confidence'] <= max_confidence]


def get_low_confidence_predictions(results: List[Dict], threshold: float = 0.7) -> List[Dict]:
    """
    Get predictions with low confidence scores.
    
    Args:
        results: List of prediction dictionaries
        threshold: Confidence threshold
        
    Returns:
        List of low-confidence predictions
    """
    return [r for r in results if r['confidence'] < threshold]


def compare_sentiments(results1: List[Dict], results2: List[Dict], 
                      label1: str = "Model 1", label2: str = "Model 2"):
    """
    Compare sentiment distributions from two result sets.
    
    Args:
        results1: First list of prediction dictionaries
        results2: Second list of prediction dictionaries
        label1: Label for first model
        label2: Label for second model
    """
    sentiment_order = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
    
    counts1 = Counter([r['sentiment'] for r in results1])
    counts2 = Counter([r['sentiment'] for r in results2])
    
    x = np.arange(len(sentiment_order))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width/2, [counts1.get(s, 0) for s in sentiment_order], 
                   width, label=label1, alpha=0.8)
    bars2 = ax.bar(x + width/2, [counts2.get(s, 0) for s in sentiment_order], 
                   width, label=label2, alpha=0.8)
    
    ax.set_xlabel('Sentiment', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Sentiment Distribution Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(sentiment_order, rotation=45, ha='right')
    ax.legend()
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage
    print("Utility Functions Demo")
    print("=" * 70)
    
    # Create sample results
    sample_results = [
        {'text': 'Great!', 'sentiment': 'Very Positive', 'confidence': 0.95},
        {'text': 'Good', 'sentiment': 'Positive', 'confidence': 0.85},
        {'text': 'Okay', 'sentiment': 'Neutral', 'confidence': 0.75},
        {'text': 'Bad', 'sentiment': 'Negative', 'confidence': 0.88},
        {'text': 'Terrible!', 'sentiment': 'Very Negative', 'confidence': 0.92},
        {'text': 'Nice', 'sentiment': 'Positive', 'confidence': 0.80},
        {'text': 'Meh', 'sentiment': 'Neutral', 'confidence': 0.65},
    ]
    
    # Generate and print summary
    print_summary_report(sample_results)
    
    # Filter examples
    print("\n" + "=" * 70)
    print("FILTERING EXAMPLES")
    print("=" * 70)
    
    positive_results = filter_by_sentiment(sample_results, 'Positive')
    print(f"\nPositive sentiments: {len(positive_results)}")
    
    high_conf = filter_by_confidence(sample_results, min_confidence=0.85)
    print(f"High confidence predictions (>=0.85): {len(high_conf)}")
    
    low_conf = get_low_confidence_predictions(sample_results, threshold=0.75)
    print(f"Low confidence predictions (<0.75): {len(low_conf)}")
