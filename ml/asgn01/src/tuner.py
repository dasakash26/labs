import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import load_and_process
from src.evaluator import train_and_eval_classifier

MODEL_CONFIGS = [
    (
        "GaussianNB",
        GaussianNB(),
        "raw",
        {"var_smoothing": np.logspace(-11, -1, 10)},
    ),
    (
        "MultinomialNB",
        MultinomialNB(),
        "minmax",
        {"alpha": [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]},
    ),
    (
        "BernoulliNB",
        BernoulliNB(),
        "binarized",
        {"alpha": [0.01, 0.1, 1.0, 2.0]},
    ),
    (
        "DecisionTree",
        DecisionTreeClassifier(random_state=42),
        "raw",
        {
            "criterion": ["gini", "entropy"],
            "max_depth": [2, 3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
        },
    ),
]


def tune_all_models():
    tuned_results = []

    for dataset_name in ["iris", "breast_cancer"]:
        data_dict = load_and_process(dataset_name)

        for name, model_obj, feature_key, param_grid in MODEL_CONFIGS:
            X_tr, X_te, y_tr, y_te = data_dict[feature_key]

            grid_search = GridSearchCV(
                estimator=model_obj,
                param_grid=param_grid,
                cv=5,
                scoring="accuracy",
                n_jobs=-1,
            )
            grid_search.fit(X_tr, y_tr)

            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_

            metrics = train_and_eval_classifier(
                model=best_model,
                X_train=X_tr,
                X_test=X_te,
                y_train=y_tr,
                y_test=y_te,
                target_names=data_dict["target_names"],
            )

            tuned_results.append(
                {
                    "dataset": dataset_name,
                    "model_name": f"Tuned_{name}",
                    "best_params": best_params,
                    "cv_score": grid_search.best_score_,
                    **metrics,
                }
            )

    return tuned_results
