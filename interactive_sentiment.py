"""
Interactive Sentiment Analysis Tool
====================================
Get user input and perform real-time sentiment analysis.
Supports 23 languages with automatic language detection.

Supported Languages:
English, Chinese, Spanish, Hindi, Arabic, Bengali, Portuguese, Russian, 
Japanese, German, Malay, Telugu, Vietnamese, Korean, French, Turkish, 
Italian, Polish, Ukrainian, Tagalog, Dutch, Swiss German, Swahili
"""

from transformers import pipeline
import sys

# Supported languages
SUPPORTED_LANGUAGES = {
    'en': 'English',
    'zh': 'Chinese',
    'es': 'Spanish',
    'hi': 'Hindi',
    'ar': 'Arabic',
    'bn': 'Bengali',
    'pt': 'Portuguese',
    'ru': 'Russian',
    'ja': 'Japanese',
    'de': 'German',
    'ms': 'Malay',
    'te': 'Telugu',
    'vi': 'Vietnamese',
    'ko': 'Korean',
    'fr': 'French',
    'tr': 'Turkish',
    'it': 'Italian',
    'pl': 'Polish',
    'uk': 'Ukrainian',
    'tl': 'Tagalog',
    'nl': 'Dutch',
    'gsw': 'Swiss German',
    'sw': 'Swahili'
}


def detect_language(text):
    """
    Simple language detection based on character patterns.
    Returns language code and confidence.
    """
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
        lang_code = detect(text)
        return lang_code, True
    except ImportError:
        # Fallback: Basic character detection if langdetect not installed
        if any('\u4e00' <= char <= '\u9fff' for char in text):
            return 'zh', False
        elif any('\u0600' <= char <= '\u06ff' for char in text):
            return 'ar', False
        elif any('\u0900' <= char <= '\u097f' for char in text):
            return 'hi', False
        elif any('\u0980' <= char <= '\u09ff' for char in text):
            return 'bn', False
        elif any('\u3040' <= char <= '\u309f' or '\u30a0' <= char <= '\u30ff' for char in text):
            return 'ja', False
        elif any('\uac00' <= char <= '\ud7af' for char in text):
            return 'ko', False
        elif any('\u0c00' <= char <= '\u0c7f' for char in text):
            return 'te', False
        elif any('\u0400' <= char <= '\u04ff' for char in text):
            return 'ru', False
        else:
            return 'en', False


def check_language_support(text):
    """
    Check if the detected language is supported.
    Returns (is_supported, language_name, detected_code)
    """
    detected_lang, has_langdetect = detect_language(text)
    
    if detected_lang in SUPPORTED_LANGUAGES:
        return True, SUPPORTED_LANGUAGES[detected_lang], detected_lang
    else:
        return False, detected_lang, detected_lang


def analyze_sentiment_interactive(pipe, text):
    """
    Analyze sentiment with language support checking.
    """
    # Check language support
    is_supported, lang_name, lang_code = check_language_support(text)
    
    if not is_supported:
        print("\n" + "="*70)
        print("WARNING: LANGUAGE NOT SUPPORTED")
        print("="*70)
        print(f"Detected language code: '{lang_code}' is not in the supported list.")
        print("\nThis model supports the following 23 languages:")
        print("-" * 70)
        for code, name in SUPPORTED_LANGUAGES.items():
            print(f"  {name} [{code}]")
        print("-" * 70)
        print("\nUnable to analyze sentiment for unsupported language.")
        print("Please provide input in one of the supported languages above.")
        return None
    
    # Language is supported - proceed with analysis
    print(f"\nDetected Language: {lang_name}")
    
    try:
        result = pipe(text)[0]
        
        # Display results
        print("\n" + "="*70)
        print("SENTIMENT ANALYSIS RESULT")
        print("="*70)
        print(f"Input Text: {text}")
        print(f"Language: {lang_name}")
        print(f"Sentiment: {result['label']}")
        print(f"Confidence: {result['score']:.2%}")
        print("="*70)
        
        # Visual confidence bar
        bar_length = int(result['score'] * 50)
        bar = "#" * bar_length + "-" * (50 - bar_length)
        print(f"Confidence Bar: [{bar}] {result['score']:.2%}")
        print("="*70)
        
        return result
        
    except Exception as e:
        print(f"\nError during analysis: {str(e)}")
        return None


def print_welcome():
    """Display welcome message."""
    print("\n" + "="*70)
    print("MULTILINGUAL SENTIMENT ANALYSIS - INTERACTIVE MODE")
    print("="*70)
    print("\nThis tool analyzes sentiment in 23 languages:")
    print("English, Chinese, Spanish, Hindi, Arabic, Bengali, Portuguese,")
    print("Russian, Japanese, German, Malay, Telugu, Vietnamese, Korean,")
    print("French, Turkish, Italian, Polish, Ukrainian, Tagalog, Dutch,")
    print("Swiss German, and Swahili.")
    print("\n" + "="*70)
    print("Commands:")
    print("  Type your text to analyze sentiment")
    print("  Type 'quit' or 'exit' to stop")
    print("  Type 'help' to see supported languages")
    print("="*70 + "\n")


def print_help():
    """Display help information."""
    print("\n" + "="*70)
    print("SUPPORTED LANGUAGES - 23 Total")
    print("="*70)
    for idx, (code, name) in enumerate(SUPPORTED_LANGUAGES.items(), 1):
        print(f"{idx:2d}. {name:<40} [{code}]")
    print("="*70 + "\n")


def analyze_single_text(text):
    """
    Analyze a single text and exit (non-interactive mode).
    """
    print("Loading sentiment analysis model...")
    print("This may take a moment on first run\n")
    
    try:
        pipe = pipeline("text-classification", model="tabularisai/multilingual-sentiment-analysis")
        print("Model loaded successfully!\n")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        print("\nPlease ensure you have internet connection and run:")
        print("   pip install transformers torch")
        sys.exit(1)
    
    analyze_sentiment_interactive(pipe, text)


def main():
    """Main interactive loop."""
    # Check if text provided as command line argument
    if len(sys.argv) > 1:
        # Non-interactive mode: analyze text from command line and exit
        text = ' '.join(sys.argv[1:])
        analyze_single_text(text)
        return
    
    print_welcome()
    
    # Load model
    print("Loading sentiment analysis model...")
    print("This may take a moment on first run\n")
    
    try:
        pipe = pipeline("text-classification", model="tabularisai/multilingual-sentiment-analysis")
        print("Model loaded successfully!\n")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        print("\nPlease ensure you have internet connection and run:")
        print("   pip install transformers torch")
        sys.exit(1)
    
    print("TIP: Press Ctrl+C at any time to exit the program\n")
    
    # Interactive loop with max iterations safety
    max_iterations = 1000
    iteration_count = 0
    
    while iteration_count < max_iterations:
        try:
            iteration_count += 1
            
            # Get user input
            user_input = input("Enter text to analyze or 'quit' to exit: ").strip()
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'q', 'stop']:
                print("\nThank you for using Multilingual Sentiment Analysis!")
                print("Goodbye!\n")
                break
            
            # Check for help command
            if user_input.lower() in ['help', 'h', '?']:
                print_help()
                continue
            
            # Check if input is empty
            if not user_input:
                print("Please enter some text to analyze.\n")
                continue
            
            # Analyze sentiment
            analyze_sentiment_interactive(pipe, user_input)
            print()
            
        except EOFError:
            # Handle end of input (Ctrl+D or piped input)
            print("\n\nEnd of input detected. Exiting.\n")
            break
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Goodbye!\n")
            break
        except Exception as e:
            print(f"\nUnexpected error: {str(e)}\n")
            continue
    
    if iteration_count >= max_iterations:
        print("\nMaximum iterations reached. Exiting for safety.\n")


if __name__ == "__main__":
    main()
