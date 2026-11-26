# Set 4 · ANN classification

[Original question](question.png)

## Question

Train an ANN on Optical Recognition of Handwritten Digits and Letter Recognition. Report accuracy, precision, recall, F-score and confusion matrices; generate ROC curves and AUC for both datasets.

A one-hidden-layer MLP satisfies the ANN requirement. A CNN is not required for these tabular feature representations.

## Data and splits

The digit dataset uses 64 block-pixel counts. The full UCI files contain separate training and test observations from different writers. The notebook preserves this boundary; it does not substitute sklearn's 1,797-example subset or pool writers before resplitting.

Letter Recognition uses 16 numeric shape/edge features, not raw character images. Its target is the first column, containing A–Z. The documented first 16,000 observations are used for training and the final 4,000 for testing. Targets can remain integers or strings; the classifier handles their class mapping.

## ANN

The network has 64 ReLU hidden units and one output per class. Hidden activations form nonlinear features. Training minimizes classification loss through gradient-based optimization. Backpropagation calculates derivatives; the optimizer updates weights.

Feature standardization improves optimization conditioning. The scaler learns training statistics only. Early stopping selects its checkpoint using an internal validation subset of training observations; the external test partition never selects the checkpoint.

| Hyperparameter | Role |
| --- | --- |
| Hidden width 64 | Representation capacity |
| ReLU | Nonlinearity |
| Maximum 300 iterations | Optimization budget |
| Early stopping | Uses training-held-out validation to limit unhelpful optimization |
| Seed 42 | Reproducible initialization and internal split |

The learned weights and biases are model parameters. Width and budget are not tuned using test accuracy. Any convergence warning remains visible.

## Classification metrics

Accuracy measures the fraction correct. Precision/recall/F1 are support-weighted across classes. The per-class report and labelled confusion heatmap expose class-specific confusions hidden by the average.

Each matrix uses the model's class order for both actual rows and predicted columns. The 26-letter matrix is larger because all classes and count annotations are retained.

## Multiclass ROC

A raw class ID cannot be thresholded meaningfully to create a multiclass ROC. Instead, treat each class as positive against all other classes and use its predicted probability as the score.

The solution pools all sample/class binary decisions into one **micro one-versus-rest ROC** per dataset. Flattened one-hot truth and probability matrices remain aligned to the model's class order. Sweeping the score threshold produces FPR and TPR; integrating this plotted curve gives the displayed AUC.

The curve, legend and result-table AUC use the same micro convention. It is not a macro AUC. ROC assesses ranking across thresholds; the confusion matrix assesses the selected argmax class decision. High AUC and lower classification accuracy can coexist.

## Comparison

The two datasets have different feature representations and class counts. A difference in scores cannot be attributed only to model quality. The table reports the number of epochs actually used, so an early-stopped fit is distinguished from the maximum budget.

## Observed results

The ANN reaches 96.44% digit accuracy and 92.83% letter accuracy, with micro OvR AUC about 0.9991 and 0.9985. Training stops after 53 and 109 epochs respectively. High micro AUC is compatible with remaining class confusions: ranking all class-vs-rest pairs is different from choosing exactly one correct class. The full matrices are saved alongside the curves.

## Sources

[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [Letter Recognition](https://archive.ics.uci.edu/dataset/59/letter+recognition). The original source files are included in data; generated tables and figures are in outputs.
