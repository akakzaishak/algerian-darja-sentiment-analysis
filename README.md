# Algerian Darja Sentiment Analysis

## Project Overview

This project focuses on sentiment analysis of Algerian Darja (Algerian Arabic dialect) comments using Natural Language Processing and Machine Learning.

The objective is to classify text into sentiment categories and compare a traditional machine learning approach with a transformer-based model.

## Project Structure

```text
Algerian_Darja_Sentiment_Analysis/
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── dziribert/
│   └── tfidf_logistic_regression.joblib
├── notebooks/
│   ├── 01_dataset_inspection_EDA.ipynb
│   ├── 02_preprocessing_TFIDF_baseline.ipynb
│   └── 03_DziriBERT_FineTuning.ipynb
├── outputs_03_dziribert/
│   ├── figures/
│   ├── final_model/
│   ├── metrics/
│   └── predictions/
├── results/
└── .gitignore
```

## Workflow

1. Dataset inspection and exploratory data analysis.
2. Data cleaning, preprocessing, and preparation.
3. TF-IDF feature extraction and Logistic Regression baseline.
4. DziriBERT fine-tuning and evaluation.
5. Model comparison and error analysis.

## Model Results

On the test set, the DziriBERT model achieved:

| Metric | Score |
|---|---:|
| Accuracy | 86.35% |
| Macro F1-score | 86.34% |
| Weighted F1-score | 86.35% |
| MCC | 0.7267 |

The TF-IDF baseline achieved 83.86% test accuracy in the comparison reported in Notebook 03.

See the `outputs_03_dziribert/metrics/` and `outputs_03_dziribert/figures/` folders for detailed evaluation results.

## Repository Contents

This repository includes the notebooks, datasets, processed data, evaluation results, predictions, figures, and model configuration/tokenizer files.

Large pretrained model weights and training checkpoints are excluded to keep the repository manageable. The DziriBERT weights must be obtained separately before loading the fine-tuned model for inference.

## Reproducing the Project

1. Clone or download this repository.
2. Install the required Python dependencies.
3. Open the notebooks in order, starting with Notebook 01.
4. Follow the workflow documented in each notebook.

## Notes

This project is developed for academic and educational purposes.

The dataset and pretrained model are subject to their respective original licenses and usage conditions.
