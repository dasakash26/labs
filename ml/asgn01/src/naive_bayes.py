from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from src.data_loader import load_and_process
from src.evaluator import train_and_eval_classifier

NB_EXPERIMENTS = [
    ("GaussianNB", GaussianNB(), "raw"),
    ("MultinomialNB", MultinomialNB(), "minmax"),
    ("BernoulliNB", BernoulliNB(), "binarized"),
]


def run_naive_bayes_models():
    all_results = []
    for dataset_name in ["iris", "breast_cancer"]:
        data_dict = load_and_process(dataset_name)

        for model_name, model_obj, feature_key in NB_EXPERIMENTS:
            X_tr, X_te, y_tr, y_te = data_dict[feature_key]

            metrics = train_and_eval_classifier(
                model=model_obj,
                X_train=X_tr,
                X_test=X_te,
                y_train=y_tr,
                y_test=y_te,
                target_names=data_dict["target_names"],
            )

            all_results.append(
                {
                    "dataset": dataset_name,
                    "model_name": model_name,
                    "feature_type": feature_key,
                    **metrics,
                }
            )

    return all_results
