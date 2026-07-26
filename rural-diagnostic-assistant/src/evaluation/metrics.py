import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)


class DiagnosticMetrics:
    @staticmethod
    def classification(y_true: list, y_pred: list, labels: list = None) -> dict:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "per_class": classification_report(
                y_true, y_pred, labels=labels, zero_division=0, output_dict=True
            ),
        }

    @staticmethod
    def sensitivity_specificity(y_true: list, y_pred: list) -> dict:
        cm = confusion_matrix(y_true, y_pred)
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0
            return {
                "sensitivity": round(sens, 4),
                "specificity": round(spec, 4),
                "ppv": round(ppv, 4),
                "npv": round(npv, 4),
            }
        return {"sensitivity": 0, "specificity": 0, "ppv": 0, "npv": 0}

    @staticmethod
    def robustness_score(accuracies: list) -> dict:
        accs = np.array(accuracies)
        return {
            "mean_accuracy": float(np.mean(accs)),
            "std_accuracy": float(np.std(accs)),
            "min_accuracy": float(np.min(accs)),
            "max_accuracy": float(np.max(accs)),
        }
