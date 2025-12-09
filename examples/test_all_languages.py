"""
Multilingual Test Examples
===========================
Test the sentiment model across all 23 supported languages.

Languages:
1. English          2. Chinese (中文)      3. Spanish (Español)
4. Hindi (हिन्दी)    5. Arabic (العربية)   6. Bengali (বাংলা)
7. Portuguese       8. Russian (Русский)   9. Japanese (日本語)
10. German (Deutsch) 11. Malay             12. Telugu (తెలుగు)
13. Vietnamese      14. Korean (한국어)     15. French (Français)
16. Turkish (Türkçe) 17. Italian (Italiano) 18. Polish (Polski)
19. Ukrainian       20. Tagalog           21. Dutch (Nederlands)
22. Swiss German    23. Swahili
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


# Test data for all 23 languages (3 examples per language: Positive, Negative, Neutral)
MULTILINGUAL_TEST_DATA = {
    "English": [
        "I absolutely love the new design of this app!",
        "The customer service was disappointing.",
        "The weather is fine, nothing special.",
    ],
    "Chinese (中文)": [
        "这家餐厅的菜味道非常棒！",
        "我对他的回答很失望。",
        "天气今天一般。",
    ],
    "Spanish (Español)": [
        "¡Me encanta cómo quedó la decoración!",
        "El servicio fue terrible y muy lento.",
        "El libro estuvo más o menos.",
    ],
    "Arabic (العربية)": [
        "الخدمة في هذا الفندق رائعة جدًا!",
        "لم يعجبني الطعام في هذا المطعم.",
        "كانت الرحلة عادية。",
    ],
    "Ukrainian (Українська)": [
        "Мені дуже сподобалася ця вистава!",
        "Обслуговування було жахливим.",
        "Книга була посередньою。",
    ],
    "Hindi (हिन्दी)": [
        "यह जगह सच में अद्भुत है!",
        "यह अनुभव बहुत खराब था।",
        "फिल्म ठीक-ठाक थी।",
    ],
    "Bengali (বাংলা)": [
        "এখানকার পরিবেশ অসাধারণ!",
        "সেবার মান একেবারেই খারাপ।",
        "খাবারটা মোটামুটি ছিল।",
    ],
    "Portuguese (Português)": [
        "Este livro é fantástico! Eu aprendi muitas coisas novas e inspiradoras.",
        "Não gostei do produto, veio quebrado.",
        "O filme foi ok, nada de especial.",
    ],
    "Japanese (日本語)": [
        "このレストランの料理は本当に美味しいです！",
        "このホテルのサービスはがっかりしました。",
        "天気はまあまあです。",
    ],
    "Russian (Русский)": [
        "Я в восторге от этого нового гаджета!",
        "Этот сервис оставил у меня только разочарование.",
        "Встреча была обычной, ничего особенного.",
    ],
    "French (Français)": [
        "J'adore ce restaurant, c'est excellent !",
        "L'attente était trop longue et frustrante.",
        "Le film était moyen, sans plus.",
    ],
    "Turkish (Türkçe)": [
        "Bu otelin manzarasına bayıldım!",
        "Ürün tam bir hayal kırıklığıydı.",
        "Konser fena değildi, ortalamaydı.",
    ],
    "Italian (Italiano)": [
        "Adoro questo posto, è fantastico!",
        "Il servizio clienti è stato pessimo.",
        "La cena era nella media.",
    ],
    "Polish (Polski)": [
        "Uwielbiam tę restaurację, jedzenie jest świetne!",
        "Obsługa klienta była rozczarowująca.",
        "Pogoda jest w porządku, nic szczególnego.",
    ],
    "Tagalog": [
        "Ang ganda ng lugar na ito, sobrang aliwalas!",
        "Hindi maganda ang serbisyo nila dito.",
        "Maayos lang ang palabas, walang espesyal.",
    ],
    "Dutch (Nederlands)": [
        "Ik ben echt blij met mijn nieuwe aankoop!",
        "De klantenservice was echt slecht.",
        "De presentatie was gewoon oké, niet bijzonder.",
    ],
    "Malay (Bahasa Melayu)": [
        "Saya suka makanan di sini, sangat sedap!",
        "Pengalaman ini sangat mengecewakan.",
        "Hari ini cuacanya biasa sahaja.",
    ],
    "Korean (한국어)": [
        "이 가게의 케이크는 정말 맛있어요!",
        "서비스가 너무 별로였어요.",
        "날씨가 그저 그렇네요.",
    ],
    "Swiss German (Schweizerdeutsch)": [
        "Ich find dä Service i de Beiz mega guet!",
        "Däs Esä het mir nöd gfalle.",
        "D Wätter hüt isch so naja.",
    ],
    "German (Deutsch)": [
        "Das Essen hier ist wirklich ausgezeichnet!",
        "Der Service war sehr enttäuschend.",
        "Das Wetter ist ganz okay heute.",
    ],
    "Telugu (తెలుగు)": [
        "ఈ రెస్టారెంట్ లో ఆహారం చాలా రుచిగా ఉంది!",
        "సేవ చాలా నిరాశపరిచింది.",
        "వాతావరణం సాధారణంగా ఉంది.",
    ],
    "Vietnamese (Tiếng Việt)": [
        "Tôi rất thích món ăn ở đây!",
        "Dịch vụ ở đây thật tệ.",
        "Thời tiết hôm nay bình thường.",
    ],
    "Swahili": [
        "Napenda sana chakula cha hapa!",
        "Huduma ilikuwa mbaya sana.",
        "Hali ya hewa ni ya kawaida tu.",
    ],
}


def test_all_languages():
    """
    Test sentiment analysis across all 23 supported languages.
    """
    print("=" * 80)
    print("MULTILINGUAL SENTIMENT ANALYSIS - COMPREHENSIVE TEST")
    print("=" * 80)
    print(f"Testing {len(MULTILINGUAL_TEST_DATA)} languages\n")
    
    # Load model
    model_name = "tabularisai/multilingual-sentiment-analysis"
    print(f"Loading model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    print("Model loaded successfully!\n")
    
    sentiment_map = {
        0: "Very Negative",
        1: "Negative",
        2: "Neutral",
        3: "Positive",
        4: "Very Positive"
    }
    
    # Track statistics
    total_texts = 0
    results_by_language = {}
    
    # Test each language
    for language, texts in MULTILINGUAL_TEST_DATA.items():
        print("=" * 80)
        print(f"Language: {language}")
        print("=" * 80)
        
        language_results = []
        
        for text in texts:
            # Tokenize
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            
            # Predict
            with torch.no_grad():
                outputs = model(**inputs)
            
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class = torch.argmax(probabilities, dim=-1).item()
            confidence = probabilities[0][predicted_class].item()
            
            sentiment = sentiment_map[predicted_class]
            
            # Store result
            language_results.append({
                'text': text,
                'sentiment': sentiment,
                'confidence': confidence
            })
            
            # Print result
            print(f"\nText: {text}")
            print(f"Sentiment: {sentiment}")
            print(f"Confidence: {confidence:.4f}")
            
            # Show all probabilities
            print("All scores:")
            for idx, label in sentiment_map.items():
                prob = probabilities[0][idx].item()
                bar = "█" * int(prob * 30)
                print(f"  {label:15s}: {prob:.4f} {bar}")
            
            total_texts += 1
        
        results_by_language[language] = language_results
        print()
    
    # Summary statistics
    print("=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total languages tested: {len(MULTILINGUAL_TEST_DATA)}")
    print(f"Total texts analyzed: {total_texts}")
    print()
    
    # Sentiment distribution per language
    print("Sentiment Distribution by Language:")
    print("-" * 80)
    for language, results in results_by_language.items():
        sentiments = [r['sentiment'] for r in results]
        avg_confidence = sum(r['confidence'] for r in results) / len(results)
        print(f"{language:25s}: {', '.join(sentiments[:3])} | Avg Conf: {avg_confidence:.3f}")
    
    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)
    
    return results_by_language


def test_specific_language(language: str):
    """
    Test sentiment analysis for a specific language.
    
    Args:
        language (str): Language name (e.g., "English", "Spanish", "Chinese (中文)")
    """
    if language not in MULTILINGUAL_TEST_DATA:
        print(f"Language '{language}' not found.")
        print(f"Available languages: {', '.join(MULTILINGUAL_TEST_DATA.keys())}")
        return
    
    print(f"\nTesting {language}...")
    print("=" * 60)
    
    model_name = "tabularisai/multilingual-sentiment-analysis"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    
    sentiment_map = {0: "Very Negative", 1: "Negative", 2: "Neutral", 3: "Positive", 4: "Very Positive"}
    
    for text in MULTILINGUAL_TEST_DATA[language]:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_class].item()
        
        print(f"\nText: {text}")
        print(f"Sentiment: {sentiment_map[predicted_class]} (Confidence: {confidence:.4f})")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Test specific language
        language = " ".join(sys.argv[1:])
        test_specific_language(language)
    else:
        # Test all languages
        test_all_languages()
