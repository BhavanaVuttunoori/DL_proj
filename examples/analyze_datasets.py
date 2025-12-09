"""
Analyze Downloaded Datasets
============================
Analyze the Swahili sentiment dataset using our sentiment model.
"""

import sys
sys.path.insert(0, 'src')

from batch_processor import BatchSentimentProcessor
from dataset_downloader import DatasetManager
import pandas as pd
from utils import (
    plot_sentiment_distribution,
    print_summary_report,
    generate_summary_stats
)


def analyze_swahili_dataset():
    """
    Analyze the Swahili sentiment dataset.
    """
    print("="*70)
    print("ANALYZING SWAHILI SENTIMENT DATASET")
    print("="*70)
    
    # Load dataset
    print("\n1. Loading dataset...")
    manager = DatasetManager()
    df = manager.load_local_dataset("swahili_sentiment_train.csv")
    
    print(f"✅ Loaded {len(df)} Swahili texts")
    print(f"\nOriginal sentiment distribution:")
    print(df['sentiment'].value_counts())
    
    # Take a sample for testing (full dataset is large)
    print("\n2. Sampling data for analysis...")
    sample_size = 100  # Analyze 100 texts
    df_sample = df.sample(n=sample_size, random_state=42)
    
    print(f"✅ Selected {len(df_sample)} random samples")
    
    # Analyze with our model
    print("\n3. Running sentiment analysis...")
    print("(This may take a minute...)")
    
    processor = BatchSentimentProcessor(batch_size=16)
    texts = df_sample['text'].dropna().tolist()
    
    results = processor.process_texts(texts, show_progress=True)
    
    # Add results to dataframe
    df_sample = df_sample[df_sample['text'].notna()].reset_index(drop=True)
    df_sample['ai_sentiment'] = [r['sentiment'] for r in results]
    df_sample['ai_confidence'] = [r['confidence'] for r in results]
    
    # Save analyzed results
    output_path = "data/swahili_analyzed_sample.csv"
    df_sample.to_csv(output_path, index=False)
    print(f"\n✅ Results saved to: {output_path}")
    
    # Generate report
    print("\n4. Analysis Report")
    print("="*70)
    print_summary_report(results)
    
    # Compare original vs AI predictions
    print("\n5. Comparison: Original vs AI Sentiment")
    print("="*70)
    comparison = pd.crosstab(
        df_sample['sentiment'], 
        df_sample['ai_sentiment'],
        margins=True
    )
    print(comparison)
    
    # Show some examples
    print("\n6. Sample Predictions")
    print("="*70)
    for i in range(min(10, len(df_sample))):
        row = df_sample.iloc[i]
        print(f"\nText: {row['text'][:80]}...")
        print(f"Original: {row['sentiment']}")
        print(f"AI Prediction: {row['ai_sentiment']} (Confidence: {row['ai_confidence']:.3f})")
    
    return df_sample, results


def analyze_sample_dataset():
    """
    Analyze the sample multilingual dataset.
    """
    print("\n\n" + "="*70)
    print("ANALYZING SAMPLE MULTILINGUAL DATASET")
    print("="*70)
    
    # Load dataset
    manager = DatasetManager()
    df = manager.load_local_dataset("sample_dataset.csv")
    
    print(f"\n✅ Loaded {len(df)} multilingual texts")
    print(f"Languages: {df['language'].unique()}")
    
    # Analyze
    print("\nRunning sentiment analysis...")
    processor = BatchSentimentProcessor(batch_size=8)
    results = processor.process_texts(df['text'].tolist(), show_progress=True)
    
    # Add results
    df['ai_sentiment'] = [r['sentiment'] for r in results]
    df['ai_confidence'] = [r['confidence'] for r in results]
    
    # Check accuracy
    print("\n" + "="*70)
    print("RESULTS BY LANGUAGE")
    print("="*70)
    
    for language in df['language'].unique():
        lang_df = df[df['language'] == language]
        print(f"\n{language}:")
        for _, row in lang_df.iterrows():
            match = "✓" if row['expected_sentiment'] == row['ai_sentiment'] else "✗"
            print(f"  {match} Expected: {row['expected_sentiment']:15s} | "
                  f"Got: {row['ai_sentiment']:15s} | "
                  f"Conf: {row['ai_confidence']:.3f}")
    
    # Calculate accuracy
    matches = (df['expected_sentiment'] == df['ai_sentiment']).sum()
    accuracy = matches / len(df) * 100
    
    print("\n" + "="*70)
    print(f"Accuracy: {accuracy:.1f}% ({matches}/{len(df)} correct)")
    print("="*70)
    
    # Save results
    output_path = "data/sample_analyzed.csv"
    df.to_csv(output_path, index=False)
    print(f"\n✅ Results saved to: {output_path}")
    
    return df, results


def main():
    """
    Main analysis function.
    """
    print("\n" + "="*70)
    print("DATASET ANALYSIS WITH SENTIMENT MODEL")
    print("="*70)
    
    # Analyze Swahili dataset
    print("\n[1/2] Analyzing Swahili Dataset...")
    try:
        swahili_df, swahili_results = analyze_swahili_dataset()
    except Exception as e:
        print(f"❌ Error analyzing Swahili dataset: {e}")
    
    # Analyze sample multilingual dataset
    print("\n[2/2] Analyzing Sample Multilingual Dataset...")
    try:
        sample_df, sample_results = analyze_sample_dataset()
    except Exception as e:
        print(f"❌ Error analyzing sample dataset: {e}")
    
    # Final summary
    print("\n\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nGenerated files in data/:")
    print("  - swahili_analyzed_sample.csv")
    print("  - sample_analyzed.csv")
    print("\nYou can now:")
    print("  1. Review the CSV files")
    print("  2. Use the results for further analysis")
    print("  3. Visualize with utils.py functions")
    print("="*70)


if __name__ == "__main__":
    main()
