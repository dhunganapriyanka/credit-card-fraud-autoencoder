# Fraud Detection with a PyOD AutoEncoder

A simple deep learning fraud detection model built with [PyOD](https://pyod.readthedocs.io/)'s
`AutoEncoder`, trained on the Kaggle "Credit Card Fraud Detection" dataset.

## How it works

An AutoEncoder is a neural network trained to reconstruct its own input. Here,
it's trained only on **normal** transactions, so it becomes very good at
rebuilding normal patterns but bad at rebuilding fraud (since it never saw
fraud during training). That gap - the **reconstruction error** - is used as
an anomaly score: high error = likely fraud.

## Setup

1. Install Python 3.10+.
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
4. Download the dataset (see `data/README.md`) and place `creditcard.csv` in `data/`.

## Run

```
python fraud_detection_autoencoder.py
```

This prints a classification report, ROC-AUC score, and confusion matrix to
the console, and saves a two-panel plot (reconstruction error distribution +
ROC curve) to `results/autoencoder_results.png`.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) -
284,807 anonymized European credit card transactions, 492 of which are fraud.
