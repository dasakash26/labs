# Set 1 · Classification

[Original question](question.png)

## Question

Apply SVM, Decision Tree, Random Forest and Naive Bayes to Early Stage Diabetes Risk Prediction and Student Academics Performance. Compare accuracy, precision, recall and F-score, and generate confusion heatmaps with class labels.

All four model families are included: **RBF SVM, Decision Tree, Random Forest and Gaussian Naive Bayes**. Only the SVM adds standardization after encoding.

## Data and target

| Dataset | Target | Predictors |
| --- | --- | --- |
| Diabetes | `class`: Positive / Negative | Age, gender and symptom responses |
| Student Academics | `esp`: end-semester performance category | Remaining social, economic and prior academic attributes |

The downloaded student file contains 131 records, although the UCI page lists 300. The solution uses all 131 available records and reports the actual shape, rather than inventing additional rows.

The student file is ARFF, not CSV. Its header declares the column names and the @DATA section contains the records. The loader reads that metadata rather than assuming the last column is the target. In particular, esp occurs inside the table and must be removed from predictors.

Using these columns defines a retrospective benchmark. For a prospective prediction claim, establish when every predictor is available; exclude attributes collected after the intended prediction time.

## Why one-hot encoding?

Nominal categories have no reliable numerical distance. Encoding categories as 0,1,2 would imply an order through the tree's thresholds. One-hot encoding gives each category an indicator instead. Categories not seen during fitting are handled without learning a new mapping from the test set.

The source tables have no missing values, so the preprocessing pipeline only learns the category vocabulary and encodes categorical columns. Numeric age passes through. If a replacement dataset has missing values, add training-fitted imputation only where needed. All four models use the same stratified 80:20 split and seed 42.

## Model comparison

A tree greedily reduces weighted class impurity. Its depth limit of five restricts complexity and keeps individual rules relatively inspectable. A forest averages the evidence from 100 randomized trees, using bootstrap sampling and feature randomness to diversify errors.

Depth, tree count and random seed are configuration choices. Split features, thresholds and class distributions are learned. Better test performance is a result of this experiment, not guaranteed by greater model complexity.

The RBF SVM uses distance-based similarity, so encoded and numeric inputs are standardized using training statistics. C controls margin-violation cost and gamma controls similarity locality. Gaussian NB estimates per-class feature means and variances under conditional independence. One-hot features are binary rather than Gaussian, so this is a simple baseline with approximate likelihood assumptions. Good predictions do not prove those assumptions hold.

## Metrics

The result table uses support-weighted precision, recall and F1. Weighted recall equals accuracy for this single-label task. Weighted F1 is the average of class F1 values, not the harmonic mean of the displayed weighted precision and recall.

Heatmap rows are actual classes; columns are predicted classes. The diagonal counts correct classifications. For diabetes, a Positive row predicted as Negative is a missed positive case. Inspect Positive recall and class supports alongside overall accuracy.

The student dataset is small, so one split can move scores considerably. The notebook includes per-class reports so a strong average does not conceal a weak class. No hyperparameter selection uses test scores.

## Observed results

Random Forest has the highest accuracy on both datasets in this split: 99.04% for Diabetes and 59.26% for Students. The student SVM reaches 55.56%; Gaussian NB reaches 37.04%. The categorical indicator representation and small sample are important limits on interpreting the Gaussian baseline. These are single-split observations, not evidence of universal model superiority.

## Sources

[Early Stage Diabetes Risk Prediction](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset), [Student Academics Performance](https://archive.ics.uci.edu/dataset/467/student+academics+performance). Dataset authors and provenance are listed on these UCI pages. The target esp follows the documented end-semester performance task.
