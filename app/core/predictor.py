from app.core.model_loader import sentiment_model


def analyze_sentiment(text: str) -> dict:
    """
    Analyze an Algerian Darja comment
    and return its sentiment and confidence.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter a comment.")

    result = sentiment_model.predict(text.strip())

    return {
        "text": text.strip(),
        "sentiment": result["label"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"]
    }
