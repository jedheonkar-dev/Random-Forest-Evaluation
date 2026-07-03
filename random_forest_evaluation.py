"""
Random Forest Evaluation
Author: Onkar Jedhe

A Random Forest Classifier built with scikit-learn on the Iris
dataset, including train/test evaluation, 5-fold cross-validation,
a confusion matrix plot, and a feature importance plot.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def load_data():
    """Load the Iris dataset and return features, labels, and names."""
    data = load_iris()
    return data.data, data.target, data.feature_names, data.target_names


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Train a RandomForestClassifier on the given training data."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="gini",
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, target_names):
    """Print accuracy and classification report; return predictions."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Test Accuracy: {accuracy * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    return y_pred


def cross_validate_model(model, X, y, cv=5):
    """Run k-fold cross-validation and print the results."""
    scores = cross_val_score(model, X, y, cv=cv)
    print(f"{cv}-Fold Cross-Validation Scores: {np.round(scores, 4)}")
    print(f"Mean CV Accuracy: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)\n")
    return scores


def plot_confusion(y_test, y_pred, target_names, out_path="confusion_matrix.png"):
    """Save a confusion matrix plot to disk."""
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(cmap="Greens")
    plt.title("Confusion Matrix - Random Forest Classifier")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Confusion matrix saved to {out_path}")


def plot_feature_importance(model, feature_names, out_path="feature_importance.png"):
    """Save a bar chart of feature importances to disk."""
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 5))
    plt.bar(range(len(importances)), importances[order], color="seagreen")
    plt.xticks(range(len(importances)), [feature_names[i] for i in order], rotation=30, ha="right")
    plt.ylabel("Importance")
    plt.title("Feature Importance - Random Forest")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Feature importance plot saved to {out_path}")


def main():
    X, y, feature_names, target_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = train_model(X_train, y_train, n_estimators=100)

    y_pred = evaluate_model(model, X_test, y_test, target_names)
    cross_validate_model(model, X, y, cv=5)

    plot_confusion(y_test, y_pred, target_names)
    plot_feature_importance(model, feature_names)


if __name__ == "__main__":
    main()
