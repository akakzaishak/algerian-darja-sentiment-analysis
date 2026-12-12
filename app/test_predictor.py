
from app.core.predictor import analyze_sentiment

comments = [
    "هاد الفيلم شباب بزاف عجبني",
    "هاد الفيلم ما عجبنيش",
    "Bravo 3lik, khdemtek chaba"
]

for comment in comments:
    result = analyze_sentiment(comment)

    print("\nComment:", result["text"])
    print("Sentiment:", result["sentiment"])
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
