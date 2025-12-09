# Model Architecture Details

## Overview

The **Multilingual Sentiment Analysis Model** is based on DistilBERT, a distilled version of BERT that retains 97% of BERT's language understanding while being 40% smaller and 60% faster.

## Base Architecture: DistilBERT

### Key Specifications

- **Model Name**: `distilbert-base-multilingual-cased`
- **Parameters**: ~135 million (0.1B)
- **Layers**: 6 transformer layers (vs 12 in BERT-base)
- **Hidden Size**: 768
- **Attention Heads**: 12
- **Max Sequence Length**: 512 tokens
- **Vocabulary Size**: ~120,000 tokens (multilingual)

### Architecture Components

```
Input Text
    ↓
Tokenization (WordPiece)
    ↓
Token Embeddings (768-dim)
    ↓
Position Embeddings (512 positions)
    ↓
6× Transformer Blocks
    ├── Multi-Head Self-Attention (12 heads)
    ├── Feed-Forward Network
    ├── Layer Normalization
    └── Residual Connections
    ↓
[CLS] Token Representation
    ↓
Classification Head (768 → 5)
    ↓
Output: 5 Sentiment Classes
```

## Fine-Tuning Architecture

### Classification Head

The model adds a classification head on top of DistilBERT:

```python
DistilBertForSequenceClassification(
  (distilbert): DistilBertModel(
    (embeddings): Embeddings(...)
    (transformer): Transformer(
      (layer): ModuleList(
        (0-5): 6 × TransformerBlock(...)
      )
    )
  )
  (pre_classifier): Linear(in_features=768, out_features=768)
  (classifier): Linear(in_features=768, out_features=5)  # 5 sentiment classes
  (dropout): Dropout(p=0.2)
)
```

### Output Layer

- **Input**: 768-dimensional [CLS] token representation
- **Hidden Layer**: Linear(768 → 768) + ReLU + Dropout(0.2)
- **Output Layer**: Linear(768 → 5) for 5 sentiment classes
- **Activation**: Softmax (applied during inference)

## Training Details

### Data

- **Source**: Synthetic multilingual data
- **Generation**: Advanced LLMs (GPT-based models)
- **Languages**: 23 languages with balanced coverage
- **Size**: Undisclosed (proprietary)

### Training Configuration

```yaml
Base Model: distilbert-base-multilingual-cased
Task: Sequence Classification
Number of Labels: 5

Training Hyperparameters:
  Epochs: 3.5
  Batch Size: 32 (estimated)
  Learning Rate: 2e-5 (typical for DistilBERT)
  Optimizer: AdamW
  Weight Decay: 0.01
  Warmup Steps: 500 (estimated)
  Max Sequence Length: 512
  Dropout: 0.2

Validation:
  Metric: Accuracy (off-by-one)
  Score: ~0.93
```

### Loss Function

**Cross-Entropy Loss** with softmax:

```
Loss = -Σ(y_true * log(y_pred))
```

Where:
- `y_true`: One-hot encoded true label
- `y_pred`: Softmax probabilities

## Tokenization

### WordPiece Tokenizer

- **Vocabulary**: ~120,000 tokens
- **Special Tokens**:
  - `[CLS]`: Classification token (start of sequence)
  - `[SEP]`: Separator token (end of sequence)
  - `[PAD]`: Padding token
  - `[UNK]`: Unknown token
  - `[MASK]`: Masked token (not used in classification)

### Example Tokenization

```python
Input: "I love this product!"
Tokens: ['[CLS]', 'I', 'love', 'this', 'product', '!', '[SEP]']
Token IDs: [101, 146, 1567, 1142, 3317, 106, 102]
```

## Inference Pipeline

### Step-by-Step Process

1. **Text Input**
   ```
   "I absolutely love this product!"
   ```

2. **Tokenization**
   ```
   tokens = tokenizer.encode(text, max_length=512, truncation=True)
   ```

3. **Forward Pass**
   ```python
   with torch.no_grad():
       outputs = model(input_ids, attention_mask)
   logits = outputs.logits  # Shape: [batch_size, 5]
   ```

4. **Softmax Activation**
   ```python
   probabilities = F.softmax(logits, dim=-1)
   # probabilities[0] = [0.01, 0.02, 0.05, 0.20, 0.72]
   ```

5. **Prediction**
   ```python
   predicted_class = torch.argmax(probabilities, dim=-1)
   # predicted_class = 4 → "Very Positive"
   ```

## Performance Characteristics

### Speed Benchmarks

| Hardware | Batch Size | Throughput (texts/sec) |
|----------|-----------|------------------------|
| CPU (Intel i7) | 1 | ~10-15 |
| CPU (Intel i7) | 32 | ~20-30 |
| GPU (NVIDIA T4) | 1 | ~50-80 |
| GPU (NVIDIA T4) | 32 | ~200-300 |
| GPU (NVIDIA A100) | 64 | ~500-700 |

### Memory Usage

- **Model Size**: ~270 MB (FP32), ~135 MB (FP16)
- **Inference Memory** (per text):
  - CPU: ~100-200 MB
  - GPU: ~300-500 MB (batch size 1)
  - GPU: ~2-4 GB (batch size 64)

## Model Optimization

### Quantization

The model can be quantized for faster inference:

```python
# INT8 quantization (reduces size by ~4x)
from transformers import AutoModelForSequenceClassification
import torch

model = AutoModelForSequenceClassification.from_pretrained(
    "tabularisai/multilingual-sentiment-analysis"
)
model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

### ONNX Export

For production deployment:

```python
# Export to ONNX format
torch.onnx.export(
    model,
    dummy_input,
    "sentiment_model.onnx",
    opset_version=14,
    input_names=['input_ids', 'attention_mask'],
    output_names=['logits'],
    dynamic_axes={
        'input_ids': {0: 'batch_size', 1: 'sequence'},
        'attention_mask': {0: 'batch_size', 1: 'sequence'},
        'logits': {0: 'batch_size'}
    }
)
```

## Limitations

### Technical Limitations

1. **Maximum Length**: 512 tokens (longer texts are truncated)
2. **Context Window**: Cannot process very long documents at once
3. **Real-time**: ~50-100ms latency per text (CPU)

### Model Limitations

1. **Synthetic Data**: Trained on synthetic data, may not capture all real-world nuances
2. **Cultural Context**: May miss cultural-specific sentiment expressions
3. **Sarcasm**: Limited ability to detect sarcasm and irony
4. **Domain Specificity**: General-purpose model, may need fine-tuning for specific domains
5. **Code-Switching**: Performance degrades with heavy language mixing

## Comparison with Alternatives

| Model | Parameters | Languages | Speed | Accuracy |
|-------|-----------|-----------|-------|----------|
| **This Model** | 135M | 23 | Fast | High |
| BERT-base-multilingual | 110M | 104 | Medium | High |
| XLM-RoBERTa | 270M | 100 | Slow | Very High |
| mBERT + Custom Head | 180M | 104 | Medium | Variable |
| DistilBERT-multilingual | 135M | 104 | Fast | High |

## References

- **DistilBERT Paper**: [Sanh et al., 2019](https://arxiv.org/abs/1910.01108)
- **BERT Paper**: [Devlin et al., 2018](https://arxiv.org/abs/1810.04805)
- **Transformers Library**: [HuggingFace](https://github.com/huggingface/transformers)
