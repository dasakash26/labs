from typing import Any
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
)


def train_and_eval_classifier(
    model: Any, X_train, X_test, y_train, y_test, target_names
):
    """
    Train And Evaluate sklearn classifier model
    """

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division="warn"
    )
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "report_text": classification_report(
            y_test, y_pred, target_names=target_names, zero_division="0"
        ),
    }
