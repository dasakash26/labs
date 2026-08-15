import os
from sklearn.tree import DecisionTreeClassifier, plot_tree
from src.data_loader import load_and_process
from src.evaluator import train_and_eval_classifier
import matplotlib.pyplot as plt


def run_decision_tree():
    all_results = []
    for dataset_name in ["iris", "breast_cancer"]:
        data_dict = load_and_process(dataset_name)
        X_tr, X_te, y_tr, y_te = data_dict["raw"]

        for criterion in ["gini", "entropy"]:
            model = DecisionTreeClassifier(criterion=criterion)

            metrics = train_and_eval_classifier(
                model, X_tr, X_te, y_tr, y_te, data_dict["target_names"]
            )

            os.makedirs("outputs", exist_ok=True)

            fig = plt.figure(figsize=(16, 10))
            plot_tree(
                model,
                feature_names=data_dict["feature_names"],
                class_names=data_dict["target_names"],
                filled=True,
                fontsize=8,
            )
            plt.title(
                f"Decision Tree ({dataset_name.upper()} - {criterion.capitalize()})"
            )
            image_path = f"outputs/dt_{dataset_name}_{criterion}.png"
            plt.savefig(image_path, bbox_inches="tight", dpi=300)
            plt.close(fig)

            all_results.append(
                {
                    "dataset": dataset_name,
                    "model_name": f"DecisionTree_{criterion}",
                    "image_path": image_path,
                    **metrics,
                }
            )
    return all_results
