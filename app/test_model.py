
from core.model_loader import sentiment_model

comment = "هاد الفيلم شباب بزاف عجبني"

result = sentiment_model.predict(comment)

print("\nPrediction result")
print("-----------------")
print("Comment:", comment)
print("Sentiment:", result["label"])
print("Confidence:", f"{result['confidence'] * 100:.2f}%")
print("Probabilities:", result["probabilities"])
