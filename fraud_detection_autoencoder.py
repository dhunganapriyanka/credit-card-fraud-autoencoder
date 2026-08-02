# Fraud detection using a PyOD AutoEncoder trained only on normal transactions.
# Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (put creditcard.csv in data/)

import os

import matplotlib.pyplot as plt
import pandas as pd
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Settings
DATA_PATH = os.path.join("data", "creditcard.csv")
RESULTS_DIR = "results"
RANDOM_STATE = 42  # keeps results the same every time we run this

os.makedirs(RESULTS_DIR, exist_ok=True)

# Load the dataset
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
fraud_count = int(df["Class"].sum())
total_count = len(df)
print(f"Fraud transactions: {fraud_count} ({fraud_count / total_count:.4%} of all transactions)")

# V1-V28 are pre-scaled from Kaggle; scale Time and Amount to match.
scaler = StandardScaler()
df["Amount"] = scaler.fit_transform(df[["Amount"]])
df["Time"] = scaler.fit_transform(df[["Time"]])

X = df.drop(columns=["Class"])
y = df["Class"]

# Split into train/test sets, keeping the same fraud percentage in both.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Train only on normal transactions so the model learns what "normal" looks like.
X_train_normal = X_train[y_train == 0]
print(f"Training on {len(X_train_normal)} normal transactions")

# contamination is our best guess at the fraud fraction, based on training data.
contamination = y_train.mean()

model = AutoEncoder(
    hidden_neuron_list=[16, 8, 8, 16],  # squeeze down, then rebuild back up
    epoch_num=30,
    contamination=contamination,
    random_state=RANDOM_STATE,
)

print("Training AutoEncoder...")
model.fit(X_train_normal)

# decision_function: higher score = worse reconstruction = more likely fraud.
test_scores = model.decision_function(X_test)
test_pred = model.predict(X_test)  # 0 = looks normal, 1 = flagged as fraud

# Check how well it did
print("\n--- Classification Report ---")
print(classification_report(y_test, test_pred, target_names=["Normal", "Fraud"]))

auc = roc_auc_score(y_test, test_scores)
print(f"ROC-AUC score: {auc:.4f}")

cm = confusion_matrix(y_test, test_pred)
print("\n--- Confusion Matrix ---")
print(cm)

# Save a couple of charts for the report/screenshot
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left chart: do fraud transactions really get a higher error score?
axes[0].hist(test_scores[y_test == 0], bins=50, alpha=0.6, label="Normal", color="steelblue")
axes[0].hist(test_scores[y_test == 1], bins=50, alpha=0.6, label="Fraud", color="crimson")
axes[0].set_title("Reconstruction Error by Class")
axes[0].set_xlabel("Reconstruction Error (Anomaly Score)")
axes[0].set_ylabel("Number of Transactions")
axes[0].legend()

# Right chart: classic ROC curve, closer to the top-left corner is better.
fpr, tpr, _ = roc_curve(y_test, test_scores)
axes[1].plot(fpr, tpr, label=f"AUC = {auc:.4f}", color="darkorange")
axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
axes[1].set_title("ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()

plt.tight_layout()
output_path = os.path.join(RESULTS_DIR, "autoencoder_results.png")
plt.savefig(output_path, dpi=150)
print(f"\nPlots saved to {output_path}")

plt.show()
