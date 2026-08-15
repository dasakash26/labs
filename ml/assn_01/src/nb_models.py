from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from src.data_loader import load_and_process
from src.train_and_eval import train_and_eval_classifier

NB_EXPERIMENTS = [
    ("GaussianNB", GaussianNB(), "raw"),
    ("MultinomialNB", MultinomialNB(), "minmax"),
    ("BernoulliNB", BernoulliNB(), "binarized"),
]


def run_naive_bayes_experiments():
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


if __name__ == "__main__":
    results = run_naive_bayes_experiments()
    for res in results:
        print(
            f"\n=== {res['dataset'].upper()} | {res['model_name']} ({res['feature_type']}) ==="
        )
        print(f"Accuracy: {res['accuracy']:.4f} | F1: {res['f1_score']:.4f}")
        print("Confusion Matrix:\n", res["confusion_matrix"])

