"""Quick verification of downloaded dataset"""
import sys
sys.path.insert(0, 'src')

from dataset_downloader import DatasetManager
import pandas as pd

# Load the dataset
manager = DatasetManager()
df = manager.load_local_dataset('swahili_sentiment_train.csv')

print("="*70)
print("SWAHILI DATASET VERIFICATION")
print("="*70)
print(f"\nDataset loaded successfully!")
print(f"Total rows: {len(df):,}")
print(f"Columns: {list(df.columns)}")

print(f"\nSentiment distribution:")
print(df['sentiment'].value_counts())

print(f"\nSample texts (first 5):")
for i in range(5):
    print(f"\n{i+1}. Sentiment: {df.iloc[i]['sentiment']}")
    print(f"   Text: {df.iloc[i]['text'][:100]}...")

print(f"\n" + "="*70)
print("✅ Dataset ready for analysis!")
print("="*70)
