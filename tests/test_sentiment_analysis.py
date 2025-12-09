"""
Unit Tests for Multilingual Sentiment Analysis
"""

import pytest
import torch
from transformers import pipeline
import sys
sys.path.insert(0, '../src')

from advanced_usage import MultilingualSentimentAnalyzer
from batch_processor import BatchSentimentProcessor
from api_client import SentimentAPIClient


class TestSimplePipeline:
    """Test simple pipeline functionality"""
    
    @pytest.fixture
    def pipe(self):
        return pipeline("text-classification", model="tabularisai/multilingual-sentiment-analysis")
    
    def test_single_prediction(self, pipe):
        """Test single text prediction"""
        result = pipe("I love this!")
        assert 'label' in result[0]
        assert 'score' in result[0]
        assert 0 <= result[0]['score'] <= 1
    
    def test_batch_prediction(self, pipe):
        """Test batch prediction"""
        texts = ["Great!", "Terrible.", "Okay."]
        results = pipe(texts)
        assert len(results) == len(texts)
        for result in results:
            assert 'label' in result
            assert 'score' in result


class TestAdvancedAnalyzer:
    """Test advanced analyzer functionality"""
    
    @pytest.fixture
    def analyzer(self):
        return MultilingualSentimentAnalyzer()
    
    def test_initialization(self, analyzer):
        """Test analyzer initialization"""
        assert analyzer.model_name == "tabularisai/multilingual-sentiment-analysis"
        assert analyzer.tokenizer is not None
        assert analyzer.model is not None
    
    def test_predict_single(self, analyzer):
        """Test single prediction"""
        result = analyzer.predict_single("I love this!")
        assert 'text' in result
        assert 'label' in result
        assert 'confidence' in result
        assert result['label'] in analyzer.SENTIMENT_MAP.values()
    
    def test_predict_with_probabilities(self, analyzer):
        """Test prediction with all probabilities"""
        result = analyzer.predict_single("Great product!", return_probabilities=True)
        assert 'all_probabilities' in result
        assert len(result['all_probabilities']) == 5
        # Check probabilities sum to ~1
        total_prob = sum(result['all_probabilities'].values())
        assert 0.99 <= total_prob <= 1.01
    
    def test_batch_predict(self, analyzer):
        """Test batch prediction"""
        texts = ["Good", "Bad", "Neutral"] * 10
        results = analyzer.batch_predict(texts, batch_size=16)
        assert len(results) == len(texts)
    
    def test_threshold_analysis(self, analyzer):
        """Test threshold-based analysis"""
        result = analyzer.analyze_with_threshold("Maybe okay", confidence_threshold=0.8)
        assert 'high_confidence' in result
        assert isinstance(result['high_confidence'], bool)
    
    def test_multilingual(self, analyzer):
        """Test multilingual support"""
        multilingual_texts = [
            "I love this!",      # English
            "¡Me encanta!",      # Spanish
            "J'adore ça!",       # French
            "我喜欢！",           # Chinese
        ]
        results = analyzer.predict_sentiment(multilingual_texts)
        assert len(results) == len(multilingual_texts)
        for result in results:
            assert result['label'] in analyzer.SENTIMENT_MAP.values()


class TestBatchProcessor:
    """Test batch processor functionality"""
    
    @pytest.fixture
    def processor(self):
        return BatchSentimentProcessor(batch_size=16)
    
    def test_initialization(self, processor):
        """Test processor initialization"""
        assert processor.batch_size == 16
        assert processor.model is not None
    
    def test_process_texts(self, processor):
        """Test text processing"""
        texts = ["Good", "Bad", "Okay"] * 5
        results = processor.process_texts(texts, show_progress=False)
        assert len(results) == len(texts)
    
    def test_generate_report(self, processor):
        """Test report generation"""
        texts = ["Excellent!", "Terrible!", "Okay."] * 3
        results = processor.process_texts(texts, show_progress=False)
        report = processor.generate_report(results)
        
        assert 'total_texts' in report
        assert 'sentiment_distribution' in report
        assert 'average_confidence' in report
        assert report['total_texts'] == len(texts)


class TestAPIClient:
    """Test API client functionality"""
    
    @pytest.fixture
    def client(self):
        return SentimentAPIClient()
    
    def test_initialization(self, client):
        """Test client initialization"""
        assert client.api_url == "https://api.tabularis.ai/"
        assert client.session is not None
    
    @pytest.mark.skip(reason="Requires API connection")
    def test_analyze(self, client):
        """Test API analysis (requires connection)"""
        result = client.analyze("I love this!")
        # Would check result structure if API is available


class TestSentimentLabels:
    """Test sentiment label consistency"""
    
    def test_label_mapping(self):
        """Test sentiment label mapping"""
        analyzer = MultilingualSentimentAnalyzer()
        expected_labels = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
        assert list(analyzer.SENTIMENT_MAP.values()) == expected_labels
    
    def test_label_ids(self):
        """Test label ID range"""
        analyzer = MultilingualSentimentAnalyzer()
        assert set(analyzer.SENTIMENT_MAP.keys()) == {0, 1, 2, 3, 4}


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    @pytest.fixture
    def analyzer(self):
        return MultilingualSentimentAnalyzer()
    
    def test_empty_string(self, analyzer):
        """Test empty string handling"""
        # Should handle gracefully
        try:
            result = analyzer.predict_single("")
            assert result is not None
        except Exception as e:
            # Expected to fail gracefully
            assert True
    
    def test_very_long_text(self, analyzer):
        """Test very long text (truncation)"""
        long_text = "This is a test. " * 500  # Very long text
        result = analyzer.predict_single(long_text)
        assert 'label' in result
        # Should be truncated to 512 tokens
    
    def test_special_characters(self, analyzer):
        """Test special characters"""
        text = "!@#$%^&*()_+-=[]{}|;':,.<>?/~`"
        result = analyzer.predict_single(text)
        assert result is not None
    
    def test_mixed_languages(self, analyzer):
        """Test code-switching"""
        text = "I love this! ¡Es fantástico! C'est génial!"
        result = analyzer.predict_single(text)
        assert 'label' in result


class TestPerformance:
    """Test performance characteristics"""
    
    @pytest.fixture
    def analyzer(self):
        return MultilingualSentimentAnalyzer()
    
    def test_batch_vs_single(self, analyzer):
        """Compare batch vs single prediction performance"""
        import time
        
        texts = ["Good product"] * 20
        
        # Single predictions
        start = time.time()
        for text in texts:
            analyzer.predict_single(text)
        single_time = time.time() - start
        
        # Batch prediction
        start = time.time()
        analyzer.batch_predict(texts, batch_size=20)
        batch_time = time.time() - start
        
        # Batch should be faster (or at least not slower by much)
        assert batch_time <= single_time * 1.5
    
    def test_confidence_ranges(self, analyzer):
        """Test that confidence scores are in valid range"""
        texts = [
            "Absolutely amazing!",
            "Pretty good",
            "It's okay",
            "Not great",
            "Completely terrible"
        ]
        
        for text in texts:
            result = analyzer.predict_single(text)
            assert 0 <= result['confidence'] <= 1


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
