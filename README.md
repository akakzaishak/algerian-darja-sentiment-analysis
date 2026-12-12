# DarjaSense — Algerian Darja Sentiment Analysis

**DarjaSense** is an AI-powered sentiment analysis project focused on understanding sentiment expressed in Algerian Arabic dialect (Darja).

The project explores traditional machine learning, transformer-based deep learning, Arabizi transliteration, and zero-shot Large Language Model (LLM) classification. It also includes an interactive web application for analyzing individual texts and datasets.

## Project Objectives

- Build a sentiment analysis system for Algerian Darja.
- Compare traditional machine learning and transformer-based approaches.
- Fine-tune DziriBERT for binary sentiment classification.
- Investigate whether Arabizi transliteration improves sentiment classification.
- Evaluate zero-shot sentiment classification using an LLM.
- Develop an interactive dashboard for sentiment analysis.

## Dataset

The original dataset contains **11,760 Algerian dialect comments** collected from Facebook, YouTube, and Twitter in the context of the 2019 Hirak period.

After preprocessing, duplicate handling, and conflicting-label removal, the cleaned dataset contains **11,650 records**.

The task is binary classification:

| Label | Meaning |
|---|---|
| 0 | Negative |
| 1 | Positive |

The dataset is divided into training, validation, and testing subsets:

| Split | Samples |
|---|---:|
| Training | 9,320 |
| Validation | 1,165 |
| Testing | 1,165 |
| **Total** | **11,650** |

## Models and Experiments

The project evaluates four approaches:

1. **TF-IDF + Logistic Regression** — traditional machine learning baseline.
2. **DziriBERT** — fine-tuned transformer model for Algerian Darja sentiment classification.
3. **DziriBERT + Arabizi Transliteration** — evaluates the impact of converting Latin-script Darja into Arabic script before classification.
4. **Groq GPT-OSS 120B** — zero-shot sentiment classification using an LLM.

### Four-model comparison

Results on 872 identical successfully evaluated test samples:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| DziriBERT | 86.70% | 86.69% |
| TF-IDF + Logistic Regression | 84.29% | 84.28% |
| Groq GPT-OSS 120B | 75.34% | 75.22% |
| DziriBERT + Transliteration | 68.81% | 68.03% |

DziriBERT achieved the strongest performance among the evaluated approaches on this shared test subset.

**Note:** These results apply to the evaluated dataset and experimental setup. They do not establish general performance across all Algerian dialect varieties.

## Project Structure

```text
Algerian_Darja_Sentiment_Analysis/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── .env
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── test_model.py
│   ├── test_predictor.py
│   │
│   ├── assets/
│   │   └── style.css
│   │
│   ├── components/
│   │   └── __init__.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── model_loader.py
│   │   └── predictor.py
│   │
│   └── generated/
│
├── data/
│   ├── raw/
│   │   └── Sentiment_dataset_of_Algerian_dialect (11760).xlsx
│   │
│   └── processed/
│       ├── clean_unique_dataset.csv
│       ├── parsed_dataset.csv
│       ├── train_split.csv
│       ├── validation_split.csv
│       ├── test_split.csv
│       └── test_transliterated.csv
│
├── models/
│   ├── tfidf_logistic_regression.joblib
│   └── dziribert/
│       ├── config.json
│       ├── model.safetensors
│       ├── pytorch_model.bin
│       ├── tokenizer_config.json
│       └── vocab.txt
│
├── notebooks/
│   ├── 01_dataset_inspection_EDA.ipynb
│   ├── 02_preprocessing_TFIDF_baseline.ipynb
│   ├── 03_DziriBERT_FineTuning.ipynb
│   ├── 04_Arabizi_Transliteration_Experiment.ipynb
│   └── 05_Groq_Zero_Shot.ipynb
│
├── outputs_03_dziribert/
│   ├── checkpoints/
│   ├── figures/
│   ├── final_model/
│   ├── metrics/
│   └── predictions/
│
├── outputs_04_transliteration/
│   ├── improved_examples.csv
│   ├── script_type_comparison.csv
│   ├── transliteration_predictions.csv
│   └── worsened_examples.csv
│
├── outputs_05_groq/
│   ├── four_model_comparison_872.csv
│   ├── four_model_comparison_reports.txt
│   ├── groq_classification_report.txt
│   ├── groq_confusion_matrix.csv
│   ├── groq_metrics.json
│   └── groq_predictions.csv
│
├── results/
│   ├── baseline_metrics.json
│   ├── baseline_test_errors.csv
│   ├── baseline_test_predictions.csv
│   ├── conflicting_duplicate_groups.csv
│   ├── duplicate_comment_groups.csv
│   ├── excluded_conflicting_label_rows.csv
│   ├── malformed_records.csv
│   └── script_distribution.csv
│
└── src/
```

*The tree above documents the project folders and principal files. Large model weights, checkpoints, and local secrets may be excluded from version control.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/akakzaishak/algerian-darja-sentiment-analysis.git
cd algerian-darja-sentiment-analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root if you intend to use the Groq experiment or any application feature requiring API credentials.

Never commit API keys or other secrets to GitHub.

## Running the Application

Start the DarjaSense dashboard from the project root:

```bash
python -m app.main
```

The application provides:

- **Overview:** Project and model information.
- **Sentiment Analyzer:** Individual Darja text classification.
- **Batch Analysis:** Sentiment analysis for multiple records.
- **Model Insights:** Evaluation metrics and visualizations.
- **About:** Project information.

The application requires the trained model files at the paths configured in `app/config.py`.

## Running Tests

Test model loading:

```bash
python -m app.test_model
```

Test the prediction pipeline:

```bash
python -m app.test_predictor
```

## Research Notebooks

The notebooks are organized according to the experimental workflow:

| Notebook | Description |
|---|---|
| 01 | Dataset inspection and exploratory data analysis |
| 02 | Text preprocessing and TF-IDF baseline |
| 03 | DziriBERT fine-tuning and evaluation |
| 04 | Arabizi transliteration experiment |
| 05 | Groq GPT-OSS zero-shot experiment |

Run the notebooks in order for the complete research workflow. Some experiments require additional model downloads or API credentials.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow/Keras where applicable
- PyTorch and Hugging Face Transformers for DziriBERT
- Gradio
- Plotly
- Groq API
- Jupyter Notebook

## Limitations

- Algerian Darja contains spelling variations, code-switching, and different writing systems.
- Some comments contain sarcasm, ambiguity, or context-dependent meanings.
- Transliteration can introduce errors and may reduce classification performance.
- Zero-shot LLM results depend on prompts, model behavior, and API availability.
- The system is an academic sentiment analysis project, not a general-purpose language understanding system.

## Academic Project

**Project:** Sentiment Analysis on Algerian Dialect Tweets (Darja)  
**University:** Ferhat Abbas Sétif 1 University  
**Faculty:** Faculty of Sciences  
**Department:** Computer Science  
**Academic Year:** 2026–2027

**Students:**
- AKAKZA Ishak

---

**DarjaSense — Understanding Algerian Darja Through AI.**
