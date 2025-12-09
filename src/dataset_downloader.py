"""
Dataset Downloader and Manager
===============================
Download and manage the Swahili sentiment dataset from Hugging Face.

Dataset: tabularisai/swahili_sentiment_dataset
URL: https://huggingface.co/datasets/tabularisai/swahili-sentiment-dataset
"""

from datasets import load_dataset
import pandas as pd
import json
from pathlib import Path
from typing import Optional, Dict, List


class DatasetManager:
    """
    Manage Hugging Face datasets for sentiment analysis.
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize dataset manager.
        
        Args:
            data_dir: Directory to store downloaded datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def download_swahili_dataset(self, save_to_csv: bool = True) -> Dict:
        """
        Download the Swahili sentiment dataset.
        
        Args:
            save_to_csv: If True, save dataset to CSV file
            
        Returns:
            Dictionary with train, validation, and test splits
        """
        print("Downloading Swahili sentiment dataset from Hugging Face...")
        print("Dataset: tabularisai/swahili_sentiment_dataset")
        
        try:
            # Load dataset
            dataset = load_dataset("tabularisai/swahili_sentiment_dataset")
            
            print(f"\n✅ Dataset downloaded successfully!")
            print(f"Available splits: {list(dataset.keys())}")
            
            # Convert to pandas DataFrames
            result = {}
            for split_name, split_data in dataset.items():
                df = pd.DataFrame(split_data)
                result[split_name] = df
                
                print(f"\n{split_name.capitalize()} set:")
                print(f"  - Rows: {len(df)}")
                print(f"  - Columns: {list(df.columns)}")
                
                # Save to CSV
                if save_to_csv:
                    csv_path = self.data_dir / f"swahili_sentiment_{split_name}.csv"
                    df.to_csv(csv_path, index=False)
                    print(f"  - Saved to: {csv_path}")
            
            return result
        
        except Exception as e:
            print(f"❌ Error downloading dataset: {e}")
            print("Please ensure you have 'datasets' library installed:")
            print("  pip install datasets")
            return {}
    
    def download_dataset(self, dataset_name: str, save_to_csv: bool = True) -> Dict:
        """
        Download any Hugging Face dataset.
        
        Args:
            dataset_name: Name of the dataset on Hugging Face
            save_to_csv: If True, save dataset to CSV file
            
        Returns:
            Dictionary with dataset splits
        """
        print(f"Downloading dataset: {dataset_name}")
        
        try:
            dataset = load_dataset(dataset_name)
            
            print(f"\n✅ Dataset downloaded successfully!")
            print(f"Available splits: {list(dataset.keys())}")
            
            result = {}
            for split_name, split_data in dataset.items():
                df = pd.DataFrame(split_data)
                result[split_name] = df
                
                print(f"\n{split_name.capitalize()} set: {len(df)} rows")
                
                if save_to_csv:
                    safe_name = dataset_name.replace("/", "_")
                    csv_path = self.data_dir / f"{safe_name}_{split_name}.csv"
                    df.to_csv(csv_path, index=False)
                    print(f"  - Saved to: {csv_path}")
            
            return result
        
        except Exception as e:
            print(f"❌ Error downloading dataset: {e}")
            return {}
    
    def load_local_dataset(self, filename: str) -> pd.DataFrame:
        """
        Load a locally saved dataset.
        
        Args:
            filename: Name of the file in data directory
            
        Returns:
            DataFrame with dataset
        """
        file_path = self.data_dir / filename
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if filename.endswith('.csv'):
            return pd.read_csv(file_path)
        elif filename.endswith('.json'):
            return pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {filename}")
    
    def explore_dataset(self, df: pd.DataFrame, name: str = "Dataset"):
        """
        Print exploration statistics for a dataset.
        
        Args:
            df: DataFrame to explore
            name: Name of the dataset
        """
        print(f"\n{'='*70}")
        print(f"{name} Exploration")
        print(f"{'='*70}")
        
        print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"\nColumns: {list(df.columns)}")
        
        print(f"\nData Types:")
        print(df.dtypes)
        
        print(f"\nFirst 5 rows:")
        print(df.head())
        
        print(f"\nMissing values:")
        print(df.isnull().sum())
        
        # If sentiment/label column exists
        for col in ['label', 'sentiment', 'target', 'class']:
            if col in df.columns:
                print(f"\n{col.capitalize()} distribution:")
                print(df[col].value_counts())
                break
    
    def create_sample_dataset(self, output_file: str = "sample_dataset.csv"):
        """
        Create a sample multilingual dataset for testing.
        
        Args:
            output_file: Name of output file
        """
        sample_data = {
            'text': [
                # English
                "I absolutely love this product!",
                "Terrible experience, very disappointed.",
                "It's okay, nothing special.",
                # Spanish
                "¡Me encanta este servicio!",
                "Muy mal, no lo recomiendo.",
                "Está bien, cumple su función.",
                # French
                "Excellent travail, très satisfait!",
                "Service horrible, jamais plus.",
                "Ça va, rien d'extraordinaire.",
                # German
                "Fantastisch! Sehr zu empfehlen!",
                "Schreckliche Qualität.",
                "In Ordnung, aber nichts Besonderes.",
                # Chinese
                "非常好的产品！",
                "很差的服务。",
                "还可以，一般般。",
                # Japanese
                "素晴らしい！最高です！",
                "最悪のサービスでした。",
                "まあまあです。",
                # Arabic
                "منتج رائع جداً!",
                "خدمة سيئة للغاية.",
                "عادي، لا بأس به.",
                # Swahili
                "Napenda sana bidhaa hii!",
                "Huduma mbaya sana.",
                "Ni sawa tu, hakuna kitu maalum.",
            ],
            'language': [
                'English', 'English', 'English',
                'Spanish', 'Spanish', 'Spanish',
                'French', 'French', 'French',
                'German', 'German', 'German',
                'Chinese', 'Chinese', 'Chinese',
                'Japanese', 'Japanese', 'Japanese',
                'Arabic', 'Arabic', 'Arabic',
                'Swahili', 'Swahili', 'Swahili',
            ],
            'expected_sentiment': [
                'Very Positive', 'Very Negative', 'Neutral',
                'Very Positive', 'Very Negative', 'Neutral',
                'Very Positive', 'Very Negative', 'Neutral',
                'Very Positive', 'Negative', 'Neutral',
                'Very Positive', 'Negative', 'Neutral',
                'Very Positive', 'Very Negative', 'Neutral',
                'Very Positive', 'Very Negative', 'Neutral',
                'Very Positive', 'Very Negative', 'Neutral',
            ]
        }
        
        df = pd.DataFrame(sample_data)
        output_path = self.data_dir / output_file
        df.to_csv(output_path, index=False)
        
        print(f"\n✅ Sample dataset created: {output_path}")
        print(f"   Rows: {len(df)}")
        print(f"   Languages: {df['language'].nunique()}")
        
        return df


def main():
    """
    Main function to download datasets.
    """
    print("="*70)
    print("Dataset Downloader for Multilingual Sentiment Analysis")
    print("="*70)
    
    manager = DatasetManager()
    
    # Option 1: Download Swahili dataset
    print("\n1. Downloading Swahili Sentiment Dataset...")
    print("-"*70)
    swahili_data = manager.download_swahili_dataset(save_to_csv=True)
    
    if swahili_data:
        # Explore the dataset
        for split_name, df in swahili_data.items():
            manager.explore_dataset(df, name=f"Swahili Dataset - {split_name.capitalize()}")
    
    # Option 2: Create sample multilingual dataset
    print("\n2. Creating Sample Multilingual Dataset...")
    print("-"*70)
    sample_df = manager.create_sample_dataset()
    manager.explore_dataset(sample_df, name="Sample Multilingual Dataset")
    
    # Summary
    print("\n" + "="*70)
    print("DOWNLOAD COMPLETE!")
    print("="*70)
    print("\nDatasets saved in: data/")
    print("\nAvailable files:")
    data_dir = Path("data")
    for file in sorted(data_dir.glob("*.csv")):
        print(f"  - {file.name}")
    
    print("\n" + "="*70)
    print("Next Steps:")
    print("="*70)
    print("1. Use batch_processor.py to analyze the datasets")
    print("2. Run: python src/batch_processor.py")
    print("3. Or integrate with your own code")


if __name__ == "__main__":
    main()
