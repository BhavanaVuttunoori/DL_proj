# API Reference

Complete API documentation for all modules in the Multilingual Sentiment Analysis toolkit.

---

## Table of Contents

1. [Simple Pipeline](#simple-pipeline)
2. [Advanced Usage](#advanced-usage)
3. [Batch Processor](#batch-processor)
4. [API Client](#api-client)
5. [Utilities](#utilities)

---

## Simple Pipeline

### `analyze_sentiment_simple(text: str) -> dict`

Analyze sentiment using the simple pipeline approach.

**Parameters:**
- `text` (str): Input text in any of the 23 supported languages

**Returns:**
- `dict`: Prediction result with 'label' and 'score' keys

**Example:**
```python
from src.simple_pipeline import analyze_sentiment_simple

result = analyze_sentiment_simple("I love this!")
print(result)  # {'label': 'Very Positive', 'score': 0.9543}
```

### `analyze_multiple_texts(texts: list) -> list`

Analyze sentiment for multiple texts at once.

**Parameters:**
- `texts` (list): List of text strings to analyze

**Returns:**
- `list`: List of prediction dictionaries

**Example:**
```python
results = analyze_multiple_texts([
    "Great product!",
    "Terrible service."
])
```

---

## Advanced Usage

### Class: `MultilingualSentimentAnalyzer`

Advanced sentiment analyzer with full control over inference.

#### `__init__(model_name: str = "tabularisai/multilingual-sentiment-analysis")`

Initialize the sentiment analyzer.

**Parameters:**
- `model_name` (str): HuggingFace model identifier

**Example:**
```python
from src.advanced_usage import MultilingualSentimentAnalyzer

analyzer = MultilingualSentimentAnalyzer()
```

#### `predict_sentiment(texts: Union[str, List[str]], return_probabilities: bool = False) -> List[Dict]`

Predict sentiment for one or more texts.

**Parameters:**
- `texts` (Union[str, List[str]]): Single text string or list of texts
- `return_probabilities` (bool): If True, return probabilities for all classes

**Returns:**
- `List[Dict]`: List of prediction dictionaries containing:
  - `text`: Original input text
  - `label`: Predicted sentiment label
  - `label_id`: Numeric class ID (0-4)
  - `confidence`: Confidence score
  - `all_probabilities` (optional): Dictionary of all class probabilities

**Example:**
```python
results = analyzer.predict_sentiment(
    ["I love this!", "This is terrible."],
    return_probabilities=True
)

for result in results:
    print(f"Text: {result['text']}")
    print(f"Sentiment: {result['label']}")
    print(f"Confidence: {result['confidence']:.4f}")
    if 'all_probabilities' in result:
        for label, prob in result['all_probabilities'].items():
            print(f"  {label}: {prob:.4f}")
```

#### `predict_single(text: str, return_probabilities: bool = False) -> Dict`

Predict sentiment for a single text.

**Parameters:**
- `text` (str): Input text string
- `return_probabilities` (bool): If True, return probabilities for all classes

**Returns:**
- `Dict`: Prediction dictionary

**Example:**
```python
result = analyzer.predict_single("Amazing product!", return_probabilities=True)
```

#### `batch_predict(texts: List[str], batch_size: int = 32) -> List[Dict]`

Predict sentiment for large lists of texts in batches.

**Parameters:**
- `texts` (List[str]): List of text strings
- `batch_size` (int): Number of texts to process at once

**Returns:**
- `List[Dict]`: List of prediction dictionaries

**Example:**
```python
large_dataset = ["text1", "text2", ...] * 100  # 1000+ texts
results = analyzer.batch_predict(large_dataset, batch_size=64)
```

#### `analyze_with_threshold(text: str, confidence_threshold: float = 0.7) -> Dict`

Analyze sentiment and flag low-confidence predictions.

**Parameters:**
- `text` (str): Input text
- `confidence_threshold` (float): Minimum confidence to accept prediction

**Returns:**
- `Dict`: Prediction dictionary with 'high_confidence' flag and optional 'warning'

**Example:**
```python
result = analyzer.analyze_with_threshold("I guess it's okay", threshold=0.8)
if not result['high_confidence']:
    print(f"Warning: {result['warning']}")
```

---

## Batch Processor

### Class: `BatchSentimentProcessor`

Process large datasets efficiently with batch processing.

#### `__init__(model_name: str = "tabularisai/multilingual-sentiment-analysis", batch_size: int = 32)`

Initialize the batch processor.

**Parameters:**
- `model_name` (str): HuggingFace model identifier
- `batch_size` (int): Number of texts to process at once

#### `process_texts(texts: List[str], show_progress: bool = True) -> List[Dict]`

Process a list of texts with batch processing.

**Parameters:**
- `texts` (List[str]): List of text strings
- `show_progress` (bool): Whether to show progress bar

**Returns:**
- `List[Dict]`: List of prediction dictionaries

#### `process_csv(input_path: str, text_column: str, output_path: Optional[str] = None) -> pd.DataFrame`

Process texts from a CSV file.

**Parameters:**
- `input_path` (str): Path to input CSV file
- `text_column` (str): Name of the column containing text
- `output_path` (Optional[str]): Path to save results

**Returns:**
- `pd.DataFrame`: DataFrame with results

**Example:**
```python
from src.batch_processor import BatchSentimentProcessor

processor = BatchSentimentProcessor(batch_size=32)
df = processor.process_csv(
    input_path="data/reviews.csv",
    text_column="review_text",
    output_path="data/reviews_analyzed.csv"
)
```

#### `process_json(input_path: str, text_key: str, output_path: Optional[str] = None) -> List[Dict]`

Process texts from a JSON file.

**Parameters:**
- `input_path` (str): Path to input JSON file
- `text_key` (str): Key containing the text in each JSON object
- `output_path` (Optional[str]): Path to save results

**Returns:**
- `List[Dict]`: List of result dictionaries

#### `generate_report(results: List[Dict]) -> Dict`

Generate a statistical report from results.

**Parameters:**
- `results` (List[Dict]): List of prediction dictionaries

**Returns:**
- `Dict`: Report dictionary with statistics including:
  - `total_texts`: Total number of texts
  - `sentiment_distribution`: Count by sentiment
  - `sentiment_percentages`: Percentage by sentiment
  - `average_confidence`: Mean confidence score
  - `min_confidence`: Minimum confidence
  - `max_confidence`: Maximum confidence

**Example:**
```python
report = processor.generate_report(results)
print(f"Total: {report['total_texts']}")
print(f"Avg Confidence: {report['average_confidence']:.4f}")
```

---

## API Client

### Class: `SentimentAPIClient`

Client for the Tabularis.AI hosted sentiment analysis API.

#### `__init__(api_url: str = "https://api.tabularis.ai/")`

Initialize the API client.

**Parameters:**
- `api_url` (str): Base URL for the API

#### `analyze(text: str, return_all_scores: bool = False, timeout: int = 30) -> Dict`

Analyze sentiment for a single text via API.

**Parameters:**
- `text` (str): Input text string
- `return_all_scores` (bool): If True, return probabilities for all classes
- `timeout` (int): Request timeout in seconds

**Returns:**
- `Dict`: API response dictionary

**Example:**
```python
from src.api_client import SentimentAPIClient

client = SentimentAPIClient()
result = client.analyze("I love the design", return_all_scores=True)
print(result)
```

#### `analyze_batch(texts: List[str], return_all_scores: bool = False, delay: float = 0.1) -> List[Dict]`

Analyze sentiment for multiple texts via API.

**Parameters:**
- `texts` (List[str]): List of text strings
- `return_all_scores` (bool): If True, return probabilities for all classes
- `delay` (float): Delay between requests in seconds (rate limiting)

**Returns:**
- `List[Dict]`: List of API response dictionaries

#### `analyze_with_retry(text: str, return_all_scores: bool = False, max_retries: int = 3, retry_delay: float = 1.0) -> Dict`

Analyze sentiment with automatic retry on failure.

**Parameters:**
- `text` (str): Input text string
- `return_all_scores` (bool): If True, return probabilities for all classes
- `max_retries` (int): Maximum number of retry attempts
- `retry_delay` (float): Delay between retries in seconds

**Returns:**
- `Dict`: API response dictionary

---

## Utilities

### Visualization Functions

#### `plot_sentiment_distribution(results: List[Dict], title: str = "Sentiment Distribution")`

Plot sentiment distribution as a bar chart.

**Parameters:**
- `results` (List[Dict]): List of prediction dictionaries
- `title` (str): Plot title

**Example:**
```python
from src.utils import plot_sentiment_distribution

plot_sentiment_distribution(results, title="Customer Review Sentiments")
```

#### `plot_confidence_distribution(results: List[Dict])`

Plot confidence score distribution as a histogram.

#### `plot_sentiment_confidence_boxplot(results: List[Dict])`

Plot confidence scores by sentiment as boxplots.

#### `plot_sentiment_heatmap(results: List[Dict])`

Plot sentiment probabilities as a heatmap (requires `all_probabilities` in results).

### Analysis Functions

#### `generate_summary_stats(results: List[Dict]) -> Dict`

Generate comprehensive summary statistics.

**Returns:**
- `Dict`: Summary statistics including:
  - `total_predictions`
  - `sentiment_distribution`
  - `sentiment_percentages`
  - `confidence_stats` (mean, median, std, min, max, quartiles)
  - `most_common_sentiment`
  - `least_common_sentiment`

#### `print_summary_report(results: List[Dict])`

Print a formatted summary report.

**Example:**
```python
from src.utils import print_summary_report

print_summary_report(results)
```

### Filtering Functions

#### `filter_by_sentiment(results: List[Dict], sentiment: str) -> List[Dict]`

Filter results by sentiment label.

**Example:**
```python
from src.utils import filter_by_sentiment

positive_results = filter_by_sentiment(results, 'Positive')
```

#### `filter_by_confidence(results: List[Dict], min_confidence: float = 0.0, max_confidence: float = 1.0) -> List[Dict]`

Filter results by confidence range.

#### `get_low_confidence_predictions(results: List[Dict], threshold: float = 0.7) -> List[Dict]`

Get predictions with low confidence scores.

### Export Functions

#### `export_results_to_csv(results: List[Dict], output_path: str)`

Export results to CSV file.

#### `export_results_to_json(results: List[Dict], output_path: str)`

Export results to JSON file.

### Comparison Functions

#### `compare_sentiments(results1: List[Dict], results2: List[Dict], label1: str = "Model 1", label2: str = "Model 2")`

Compare sentiment distributions from two result sets.

---

## Data Structures

### Prediction Dictionary

Standard prediction result format:

```python
{
    'text': str,              # Original input text
    'sentiment': str,         # Predicted label (e.g., "Positive")
    'label': str,             # Alias for sentiment
    'sentiment_id': int,      # Numeric class ID (0-4)
    'label_id': int,          # Alias for sentiment_id
    'confidence': float,      # Confidence score (0.0-1.0)
    'score': float,           # Alias for confidence
    'all_probabilities': {    # Optional: all class probabilities
        'Very Negative': float,
        'Negative': float,
        'Neutral': float,
        'Positive': float,
        'Very Positive': float
    }
}
```

### Sentiment Label Mapping

```python
SENTIMENT_MAP = {
    0: "Very Negative",
    1: "Negative",
    2: "Neutral",
    3: "Positive",
    4: "Very Positive"
}
```

---

## Error Handling

All functions handle common errors gracefully:

```python
try:
    result = analyzer.predict_single("text")
except Exception as e:
    print(f"Error: {e}")
```

Common errors:
- `ValueError`: Invalid input format
- `RuntimeError`: Model loading failed
- `KeyError`: Missing required field
- `TimeoutError`: API request timeout

---

## Performance Tips

1. **Batch Processing**: Use `batch_predict()` for large datasets
2. **GPU Acceleration**: Model automatically uses GPU if available
3. **Caching**: Load model once and reuse for multiple predictions
4. **Optimal Batch Size**: 
   - CPU: 16-32
   - GPU (8GB): 64-128
   - GPU (16GB+): 128-256

---

For more examples, see the `examples/` directory.
