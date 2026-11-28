"""Utility helpers for model training and evaluation."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt


def split_data(df: pd.DataFrame, test_df: pd.DataFrame):
    """Split dataframe into train/validation/test sets."""
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=123, stratify=y
    )

    X_test = test_df
    return X_train, X_val, X_test, y_train, y_val


def plot_roc_curve(y_true, y_score_1, y_score_2, y_score_3, labels: list) -> list:
    """Plot a ROC curve and return the AUC."""
    fpr_1, tpr_1, _ = roc_curve(y_true, y_score_1)
    auc_1 = roc_auc_score(y_true, y_score_1)

    fpr_2, tpr_2, _ = roc_curve(y_true, y_score_2)
    auc_2 = roc_auc_score(y_true, y_score_2)

    fpr_3, tpr_3, _ = roc_curve(y_true, y_score_3)
    auc_3 = roc_auc_score(y_true, y_score_3)
    plt.figure()
    plt.plot(fpr_1, tpr_1, label=f"{labels[0]} AUC = {auc_1:.3f}")
    plt.plot(fpr_2, tpr_2, label=f"{labels[1]} AUC = {auc_2:.3f}")
    plt.plot(fpr_3, tpr_3, label=f"{labels[2]} AUC = {auc_3:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve For Models")
    plt.legend()
    plt.tight_layout()
    plt.show()
    return auc_1, auc_2, auc_3


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset

    raw = load_dataset("data/raw/train.csv")
    clean = clean_dataset(raw)
    raw_test = load_dataset("data/raw/test.csv")
    clean_test = clean_dataset(raw_test)
    X_train, X_val, X_test, y_train, y_val = split_data(clean, clean_test)
    print("Train size:", X_train.shape)
    print("Validation size:", X_val.shape)
    print("Test size:", X_test.shape)
