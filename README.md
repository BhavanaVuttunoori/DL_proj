# 🌍 Multilingual Sentiment Analysis

A comprehensive toolkit for sentiment analysis across **23 languages** using the state-of-the-art `tabularisai/multilingual-sentiment-analysis` model.

[![Model](https://img.shields.io/badge/🤗%20HuggingFace-Model-yellow)](https://huggingface.co/tabularisai/multilingual-sentiment-analysis)
[![License](https://img.shields.io/badge/License-CC--BY--NC--4.0-blue.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)

## 📋 Table of Contents

- [Overview](#overview)
- [Supported Languages](#supported-languages)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Model Details](#model-details)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Contributing](#contributing)
- [License](#license)
- [Citation](#citation)

## 🎯 Overview

This project provides a complete implementation suite for the multilingual sentiment analysis model from Tabularis AI. The model supports **23 languages** and classifies text into **5 sentiment categories**:

- **Very Negative** (0)
- **Negative** (1)
- **Neutral** (2)
- **Positive** (3)
- **Very Positive** (4)

## 🌐 Supported Languages

| # | Language | Native Name | # | Language | Native Name |
|---|----------|-------------|---|----------|-------------|
| 1 | English | English | 13 | Vietnamese | Tiếng Việt |
| 2 | Chinese | 中文 | 14 | Korean | 한국어 |
| 3 | Spanish | Español | 15 | French | Français |
| 4 | Hindi | हिन्दी | 16 | Turkish | Türkçe |
| 5 | Arabic | العربية | 17 | Italian | Italiano |
| 6 | Bengali | বাংলা | 18 | Polish | Polski |
| 7 | Portuguese | Português | 19 | Ukrainian | Українська |
| 8 | Russian | Русский | 20 | Tagalog | Tagalog |
| 9 | Japanese | 日本語 | 21 | Dutch | Nederlands |
| 10 | German | Deutsch | 22 | Swiss German | Schweizerdeutsch |
| 11 | Malay | Bahasa Melayu | 23 | Swahili | Kiswahili |
| 12 | Telugu | తెలుగు | | | |

## ✨ Features

- **🚀 Simple Pipeline Interface** - Get started with just 4 lines of code
- **🎛️ Advanced Control** - Full access to model internals and probabilities
- **📊 Batch Processing** - Efficiently process large datasets
- **🌐 API Client** - Interact with hosted Tabularis AI API
- **📈 Visualization Tools** - Built-in plotting and analysis utilities
- **🧪 Comprehensive Tests** - Examples for all 23 languages
- **📓 Jupyter Notebooks** - Interactive tutorials and demos
- **⚡ GPU Support** - Automatic GPU acceleration when available

## 🔧 Installation

### Option 1: Using pip (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/multilingual-sentiment-analysis.git
cd multilingual-sentiment-analysis

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Option 2: Using Conda

```bash
# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate sentiment-analysis
```

### Option 3: Direct Installation

```bash
pip install transformers torch pandas numpy matplotlib seaborn requests tqdm
```

## 🚀 Quick Start

### Simple Pipeline (4 lines!)

```python
from transformers import pipeline

# Load model
pipe = pipeline("text-classification", model="tabularisai/multilingual-sentiment-analysis")

# Analyze sentiment
result = pipe("I absolutely love this product!")
print(result)  # [{'label': 'Very Positive', 'score': 0.9543}]
```

### Advanced Usage

```python
from src.advanced_usage import MultilingualSentimentAnalyzer

# Initialize analyzer
analyzer = MultilingualSentimentAnalyzer()

# Analyze with all probabilities
result = analyzer.predict_single(
    "This is amazing!",
    return_probabilities=True
)

print(f"Sentiment: {result['label']}")
print(f"Confidence: {result['confidence']:.4f}")
print("All Probabilities:", result['all_probabilities'])
```

## 📚 Usage Examples

### Example 1: Multilingual Analysis

```python
from src.simple_pipeline import analyze_multiple_texts

texts = [
    "I love this!",              # English
    "¡Me encanta!",              # Spanish
    "J'adore ça!",               # French
    "我喜欢这个！",               # Chinese
    "これが大好きです！",         # Japanese
]

results = analyze_multiple_texts(texts)
for text, result in zip(texts, results):
    print(f"{text}: {result['label']} ({result['score']:.2f})")
```

### Example 2: Batch Processing CSV

```python
from src.batch_processor import BatchSentimentProcessor

# Initialize processor
processor = BatchSentimentProcessor(batch_size=32)

# Process CSV file
df = processor.process_csv(
    input_path="data/reviews.csv",
    text_column="review_text",
    output_path="data/reviews_analyzed.csv"
)

print(df[['review_text', 'sentiment', 'confidence']].head())
```

### Example 3: Using the API

```python
from src.api_client import SentimentAPIClient

# Initialize client
client = SentimentAPIClient()

# Analyze text
result = client.analyze("I love the design", return_all_scores=True)
print(result)
```

### Example 4: Visualization

```python
from src.utils import plot_sentiment_distribution, print_summary_report

# Assuming you have results from analysis
results = [...]  # Your analysis results

# Plot distribution
plot_sentiment_distribution(results, title="Customer Review Sentiments")

# Print detailed report
print_summary_report(results)
```

## 🔬 Model Details

### Architecture

- **Base Model**: `distilbert/distilbert-base-multilingual-cased`
- **Type**: DistilBERT (Distilled BERT)
- **Parameters**: ~135M (0.1B)
- **Max Sequence Length**: 512 tokens
- **Output**: 5 sentiment classes

### Training

- **Training Data**: Synthetic multilingual data generated by advanced LLMs
- **Training Epochs**: 3.5
- **Validation Accuracy**: ~0.93 (off-by-one metric)
- **Languages**: 23 languages with balanced coverage

### Performance

- **Downloads**: 467,566+ (last month)
- **Applications**: 100+ Hugging Face Spaces
- **Inference Speed**: ~50-100 texts/second (GPU), ~10-20 texts/second (CPU)

## 📁 Project Structure

```
multilingual-sentiment-analysis/
│
├── src/                          # Source code
│   ├── simple_pipeline.py        # Simple 4-line interface
│   ├── advanced_usage.py         # Advanced analyzer class
│   ├── batch_processor.py        # Batch processing utilities
│   ├── api_client.py             # API client implementation
│   └── utils.py                  # Visualization & helper functions
│
├── examples/                     # Example scripts
│   └── test_all_languages.py    # Test all 23 languages
│
├── notebooks/                    # Jupyter notebooks
│   └── interactive_demo.ipynb   # Interactive tutorial
│
├── tests/                        # Unit tests
│   └── (test files)
│
├── data/                         # Data directory
│   └── (sample datasets)
│
├── docs/                         # Documentation
│   ├── model_architecture.md
│   ├── api_reference.md
│   └── training_details.md
│
├── requirements.txt              # Python dependencies
├── environment.yml               # Conda environment
├── setup.py                      # Package setup
├── .gitignore                   # Git ignore file
└── README.md                     # This file
```

## 📖 API Reference

### MultilingualSentimentAnalyzer

```python
class MultilingualSentimentAnalyzer:
    def __init__(self, model_name: str = "tabularisai/multilingual-sentiment-analysis")
    def predict_sentiment(self, texts: Union[str, List[str]], return_probabilities: bool = False) -> List[Dict]
    def predict_single(self, text: str, return_probabilities: bool = False) -> Dict
    def batch_predict(self, texts: List[str], batch_size: int = 32) -> List[Dict]
    def analyze_with_threshold(self, text: str, confidence_threshold: float = 0.7) -> Dict
```

### BatchSentimentProcessor

```python
class BatchSentimentProcessor:
    def __init__(self, model_name: str, batch_size: int = 32)
    def process_texts(self, texts: List[str], show_progress: bool = True) -> List[Dict]
    def process_csv(self, input_path: str, text_column: str, output_path: Optional[str] = None) -> pd.DataFrame
    def process_json(self, input_path: str, text_key: str, output_path: Optional[str] = None) -> List[Dict]
    def generate_report(self, results: List[Dict]) -> Dict
```

### SentimentAPIClient

```python
class SentimentAPIClient:
    def __init__(self, api_url: str = "https://api.tabularis.ai/")
    def analyze(self, text: str, return_all_scores: bool = False, timeout: int = 30) -> Dict
    def analyze_batch(self, texts: List[str], return_all_scores: bool = False, delay: float = 0.1) -> List[Dict]
    def analyze_with_retry(self, text: str, max_retries: int = 3, retry_delay: float = 1.0) -> Dict
```

## 🎓 Use Cases

- **📱 Social Media Monitoring** - Track brand sentiment across platforms
- **🛍️ E-commerce** - Analyze product reviews and customer feedback
- **📰 News Analysis** - Monitor public opinion on news articles
- **🏢 Customer Service** - Prioritize support tickets by sentiment
- **📊 Market Research** - Understand customer satisfaction globally
- **🌏 Global Brand Monitoring** - Track sentiment across multiple markets

## ⚠️ Ethical Considerations

- Model trained on **synthetic data** to reduce human annotation bias
- Validation in real-world scenarios is **recommended**
- May not capture all cultural nuances and context
- **Non-commercial license** - Commercial use requires permission

## 📄 License

This project uses the model under **CC-BY-NC-4.0** (Creative Commons Attribution-NonCommercial 4.0).

- ✅ Free for personal and research use
- ❌ Commercial use requires license from Tabularis AI
- 📧 Contact: info@tabularis.ai

## 📚 Citation

If you use this model in your research, please cite:

```bibtex
@misc{tabularisai_2025,
    author       = { tabularisai and Samuel Gyamfi and Vadim Borisov and Richard H. Schreiber },
    title        = { multilingual-sentiment-analysis (Revision 69afb83) },
    year         = 2025,
    url          = { https://huggingface.co/tabularisai/multilingual-sentiment-analysis },
    doi          = { 10.57967/hf/5968 },
    publisher    = { Hugging Face }
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🔗 Links

- **Model Card**: https://huggingface.co/tabularisai/multilingual-sentiment-analysis
- **Dataset**: https://huggingface.co/datasets/tabularisai/swahili-sentiment-dataset
- **Tabularis AI**: https://tabularis.ai
- **Discord**: https://discord.gg/sznxwdqBXj

## 📞 Contact

For questions, support, or commercial licensing:

- **Email**: info@tabularis.ai
- **Website**: https://tabularis.ai

---

**Made with ❤️ by the Sentiment Analysis Community**

*Last Updated: December 2025*
