import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report,
)


class DiagnosticMetrics:
    @staticmethod
    def classification_metrics(y_true: list, y_pred: list, labels: list = None) -> dict:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "classification_report": classification_report(
                y_true, y_pred, labels=labels, zero_division=0, output_dict=True
            ),
        }

    @staticmethod
    def sensitivity_specificity(y_true: list, y_pred: list) -> dict:
        cm = confusion_matrix(y_true, y_pred)
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            return {"sensitivity": sensitivity, "specificity": specificity}
        return {"sensitivity": 0, "specificity": 0}

    @staticmethod
    def calibration_metrics(probabilities: list, y_true: list) -> dict:
        probs = np.array(probabilities)
        acc = np.mean((probs >= 0.5) == np.array(y_true))
        ece = np.mean(np.abs(
            np.mean(probs >= 0.5) - np.mean(y_true)
        ))
        return {"accuracy": acc, "expected_calibration_error": ece}
