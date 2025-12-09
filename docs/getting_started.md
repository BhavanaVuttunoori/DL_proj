# Getting Started Guide

## Quick Setup (5 minutes)

### 1. Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- 4GB RAM minimum (8GB+ recommended)
- GPU optional (but recommended for large datasets)

### 2. Installation

#### Option A: Clone and Install

```bash
# Clone the repository
git clone https://github.com/yourusername/multilingual-sentiment-analysis.git
cd multilingual-sentiment-analysis

# Install dependencies
pip install -r requirements.txt
```

#### Option B: Conda Environment

```bash
# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate sentiment-analysis
```

### 3. First Test

Create a file `test_sentiment.py`:

```python
from transformers import pipeline

# Load model
pipe = pipeline("text-classification", 
                model="tabularisai/multilingual-sentiment-analysis")

# Test it!
result = pipe("I absolutely love this product!")
print(result)
```

Run it:
```bash
python test_sentiment.py
```

Expected output:
```
[{'label': 'Very Positive', 'score': 0.9543}]
```

🎉 **Congratulations!** You're all set up!

---

## Basic Usage Examples

### Example 1: Simple Analysis

```python
from src.simple_pipeline import analyze_sentiment_simple

# Analyze a review
text = "The customer service was excellent!"
result = analyze_sentiment_simple(text)

print(f"Sentiment: {result['label']}")
print(f"Confidence: {result['score']:.2%}")
```

### Example 2: Multiple Languages

```python
from src.simple_pipeline import analyze_multiple_texts

texts = [
    "I love this!",           # English
    "¡Me encanta esto!",      # Spanish
    "J'adore ça!",            # French
    "我喜欢这个！",            # Chinese
]

results = analyze_multiple_texts(texts)
for text, result in zip(texts, results):
    print(f"{text} → {result['label']}")
```

### Example 3: Advanced Analysis

```python
from src.advanced_usage import MultilingualSentimentAnalyzer

# Initialize
analyzer = MultilingualSentimentAnalyzer()

# Get detailed analysis
result = analyzer.predict_single(
    "This product is amazing!",
    return_probabilities=True
)

print(f"Sentiment: {result['label']}")
print(f"Confidence: {result['confidence']:.4f}")
print("\nAll probabilities:")
for label, prob in result['all_probabilities'].items():
    print(f"  {label}: {prob:.4f}")
```

---

## Working with Files

### Analyze CSV File

```python
from src.batch_processor import BatchSentimentProcessor

# Initialize processor
processor = BatchSentimentProcessor(batch_size=32)

# Process your CSV
df = processor.process_csv(
    input_path="your_reviews.csv",
    text_column="review_text",
    output_path="analyzed_reviews.csv"
)

# View results
print(df[['review_text', 'sentiment', 'confidence']].head())
```

### Analyze JSON File

```python
data = processor.process_json(
    input_path="reviews.json",
    text_key="text",
    output_path="analyzed_reviews.json"
)
```

---

## Using the API

### Simple API Call

```python
from src.api_client import SentimentAPIClient

# Initialize client
client = SentimentAPIClient()

# Analyze text
result = client.analyze("I love the design")
print(result)
```

### Batch API Processing

```python
texts = [
    "Great product!",
    "Disappointing quality.",
    "It's okay."
]

results = client.analyze_batch(texts, delay=0.2)
for text, result in zip(texts, results):
    print(f"{text}: {result}")
```

---

## Visualization

### Basic Plots

```python
from src.utils import (
    plot_sentiment_distribution,
    plot_confidence_distribution,
    print_summary_report
)

# Your results from analysis
results = [...]

# Visualize
plot_sentiment_distribution(results)
plot_confidence_distribution(results)

# Print summary
print_summary_report(results)
```

---

## Interactive Notebook

For a hands-on tutorial:

```bash
jupyter notebook notebooks/interactive_demo.ipynb
```

---

## Testing

Run the test suite:

```bash
# Install pytest
pip install pytest

# Run tests
pytest tests/ -v
```

---

## Common Issues

### Issue: Model Download Takes Forever

**Solution:** Large model file (~270MB). First download takes time. Subsequent loads are instant (cached).

```python
# Pre-download the model
from transformers import AutoModel
AutoModel.from_pretrained("tabularisai/multilingual-sentiment-analysis")
```

### Issue: Out of Memory

**Solution:** Reduce batch size

```python
# For CPU or low memory
processor = BatchSentimentProcessor(batch_size=8)
```

### Issue: Slow Processing

**Solutions:**
1. Use GPU if available
2. Increase batch size (if you have RAM)
3. Use the API for production workloads

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
```

---

## Next Steps

1. ✅ **Read the full README**: `README.md`
2. 📚 **Check API docs**: `docs/api_reference.md`
3. 🏗️ **Explore architecture**: `docs/model_architecture.md`
4. 📓 **Try the notebook**: `notebooks/interactive_demo.ipynb`
5. 🧪 **Run examples**: Check `examples/` folder

---

## Getting Help

- **Documentation**: Check `docs/` folder
- **Examples**: See `examples/` folder
- **Issues**: Report on GitHub
- **Commercial**: info@tabularis.ai

---

**Happy Analyzing! 🚀**
