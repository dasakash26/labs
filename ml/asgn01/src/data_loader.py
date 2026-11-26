from sklearn.datasets import load_breast_cancer, load_iris
from typing import Dict, Tuple, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import numpy as np


def load_and_process(dataset: str) -> Dict[str, Tuple]:
    data: Any
    if dataset.lower() == "iris":
        data = load_iris()
    elif dataset.lower() == "breast_cancer":
        data = load_breast_cancer()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    print("Hello, World")

    X, y = data.data, data.target
    feature_names, target_names = data.feature_names, data.target_names

    print(X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = MinMaxScaler()
    X_train_mmx = scaler.fit_transform(X_train)
    X_test_mmx = scaler.transform(X_test)

    median_thresh = np.median(X_train, axis=0)
    X_train_bin = (X_train > median_thresh).astype("int")
    X_test_bin = (X_test > median_thresh).astype("int")

    return {
        "feature_names": feature_names,
        "target_names": target_names,
        "raw": (X_train, X_test, y_train, y_test),
        "minmax": (X_train_mmx, X_test_mmx, y_train, y_test),
        "binarized": (X_train_bin, X_test_bin, y_train, y_test),
    }


if __name__ == "__main__":
    load_and_process("breast_cancer")
