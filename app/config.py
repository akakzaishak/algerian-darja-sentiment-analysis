
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "outputs_03_dziribert" / "final_model"

APP_TITLE = "DarjaSense"
APP_SUBTITLE = "Algerian Darja Sentiment Intelligence"

MAX_TEXT_LENGTH = 1000
MAX_BATCH_ROWS = 1500

LABEL_COLORS = {
    "POSITIVE": "#16A34A",
    "NEGATIVE": "#DC2626"
}

MODEL_NAME = "Fine-tuned DziriBERT"
MODEL_ACCURACY = 86.35
MODEL_F1 = 86.34

DATASET_SIZE = 11650
