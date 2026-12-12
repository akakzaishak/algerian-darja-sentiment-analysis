
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs_03_dziribert"
    / "final_model"
)


class SentimentModel:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = None
        self.model = None
        self.loaded = False

    def load(self):

        if self.loaded:
            return

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model directory not found: {MODEL_PATH}"
            )

        print(f"Loading DziriBERT on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH)
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_PATH)
        )

        self.model.to(self.device)
        self.model.eval()

        self.loaded = True

        print("DziriBERT loaded successfully!")

    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please enter a valid comment.")

        self.load()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

        predicted_id = int(torch.argmax(probabilities).item())

        id2label = self.model.config.id2label

        predicted_label = id2label[predicted_id].upper()

        confidence = float(probabilities[predicted_id].item())

        return {
            "label": predicted_label,
            "confidence": confidence,
            "probabilities": {
                id2label[i].upper(): float(probabilities[i].item())
                for i in range(len(probabilities))
            }
        }


# Shared model instance
sentiment_model = SentimentModel()
