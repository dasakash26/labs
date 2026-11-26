# Machine Learning Assignment 1

Classification study on UCI Iris and Wisconsin Breast Cancer datasets using Naive Bayes and Decision Trees with hyperparameter tuning and automated PDF report generation.

## Features
- **Naive Bayes Suite**: GaussianNB, MultinomialNB, and BernoulliNB models.
- **Decision Trees**: Gini Impurity and Entropy tree classifiers with exported node split diagrams.
- **Hyperparameter Tuning**: 5-fold cross-validation `GridSearchCV` reaching $\ge 90\%$ test accuracy.
- **Automated PDF Report**: Formatted 5-page submission report with tables, decision tree flowcharts, and confusion matrix heatmaps.

## Project Structure
```text
assn_01/
├── main.py                # CLI entry point
├── README.md              # Project documentation
├── viva_guide.md          # Viva defense & technical questions guide
├── outputs/               # Saved plots, heatmaps, and final PDF report
└── src/
    ├── __init__.py        # Package marker
    ├── data_loader.py     # Dataset loading & preprocessing
    ├── evaluator.py       # Classifier trainer & metrics evaluator
    ├── naive_bayes.py     # Naive Bayes experiment runner
    ├── decision_tree.py   # Decision tree classifier & plot exporter
    ├── tuner.py           # GridSearchCV hyperparameter optimization
    └── report.py          # FPDF report builder
```

## How to Run

### Generate Submission Report PDF
```bash
uv run main.py --roll "YOUR_ROLL_NUMBER" --name "YOUR_FULL_NAME"
```
Output PDF will be generated in `outputs/<RollNo>_<FullName>.pdf`.
