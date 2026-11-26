# SVM, MLP, forests and PCA

## Model choices

The useful distinction is the learning objective: margin regularization for SVM, loss optimization over composed nonlinear layers for MLP, and variance reduction through randomized trees for forests. PCA optimizes representation variance rather than classification performance.

| Model | Learned quantities | Hyperparameters |
| --- | --- | --- |
| SVM | Support-vector coefficients and intercept | C, kernel, gamma |
| MLP | Weights and biases | Layer widths, learning rate, regularization |
| Forest | Each tree's splits and predictions | Tree count, depth, feature-sampling settings |
| PCA | Projection directions | Number of retained components |

## SVM

### Margin

A binary linear classifier uses a boundary w·x+b=0. Many boundaries may separate the same examples. SVM prefers a wide margin: keep the closest examples far from the boundary.

Distance to the boundary is |w·x+b|/||w||. Under canonical margin constraints, the width between the margin planes is 2/||w||. Minimizing the weight norm therefore encourages a wider margin.

**Support vectors** are examples with nonzero coefficients in the decision function. In a soft-margin model they can lie on or inside the margin, including misclassified examples.

### Overlap and C

Perfect separation may be impossible or may require an overly complicated rule. A soft-margin SVM balances model regularization against margin violations:

```text
objective = ½||w||² + C × total violation
```

Larger C makes violations more costly. Smaller C permits more violations in exchange for stronger regularization. Neither setting guarantees better test performance.

### Kernels

A kernel calculates similarity corresponding to an inner product in another feature space. This permits nonlinear boundaries without explicitly constructing every transformed feature.

| Kernel | Similarity | Interpretation |
| --- | --- | --- |
| Linear | x·z | Linear boundary in the original space |
| Polynomial | (gamma × x·z + offset)^degree | Feature interactions |
| RBF | exp(−gamma × ||x−z||²) | Local similarity based on distance |
| Sigmoid | tanh(gamma × x·z + offset) | Nonlinear similarity, sensitive to settings |

For squared distance 4, gamma 0.05 gives RBF similarity about 0.819; gamma 0.5 gives 0.135. Larger gamma makes influence more local. Large gamma together with a large C can produce a highly intricate boundary.

Feature scale matters: changing units changes distances and therefore similarities. A feature measured in thousands can otherwise overwhelm one measured in fractions.

## MLP

### Neurons and nonlinearities

A neuron computes z=w·x+b, then applies an activation. Hidden layers combine these responses to form new features. Without nonlinear activations, stacked linear layers are still one linear transformation.

ReLU outputs max(0,z). A final classification layer produces logits: one unconstrained score per class. Softmax converts them into positive values summing to one. Cross-entropy penalizes low probability assigned to the correct class.

### Optimization

Backpropagation computes loss gradients through the chain rule; the optimizer determines the update. For multiclass softmax cross-entropy, the derivative with respect to each logit is predicted probability minus the one-hot target. This error propagates through the hidden layers.

ReLU networks can represent nonlinear regions, but greater width/depth increases estimation and optimization demands. Feature scaling affects gradient conditioning. Training and validation curves help distinguish optimization failure from excessive capacity; low training performance alone does not prove underfitting.

### Training choices

| Hyperparameter | Tradeoff |
| --- | --- |
| Hidden-layer sizes | More capacity, but more estimation and computation |
| Learning rate | Small updates can be slow; large updates can be unstable |
| Batch size | Changes update noise and memory requirements |
| Regularization strength | Discourages overly large weights |
| Epoch/iteration limit | Limits optimization time; does not ensure convergence |

One epoch visits fitting examples once. Early stopping uses validation behavior to decide when further training is unhelpful. A training loss decrease alone does not establish improved generalization.

## Random forest

A single tree can vary greatly when its training data changes. A forest trains many trees with different bootstrap samples and random candidate feature subsets. Diversifying their errors helps their combination reduce variance.

Bootstrap sampling draws training rows with replacement. Some rows appear repeatedly and others are absent from a tree's sample. Feature randomness prevents the same strong predictor from dominating every split across every tree.

| Hyperparameter | Effect |
| --- | --- |
| Number of trees | More trees generally stabilize aggregation at additional cost |
| Maximum depth / leaf size | Controls complexity of individual trees |
| Features considered per split | Changes tree diversity and individual strength |

In scikit-learn classification, tree probability estimates are averaged and the greatest average selects a class. Forests are not boosting: trees are not trained sequentially to fix earlier trees' errors. Raw trees generally do not require scaling.

## PCA

### Objective

PCA seeks orthogonal directions of maximal successive variance. For centered data X, the first direction solves:

```text
maximize Var(Xw), subject to ||w|| = 1
```

Later directions are constrained to be orthogonal to earlier ones. Eigenvectors of the covariance matrix give directions and eigenvalues give their variances; implementations can use SVD directly. Keeping k directions minimizes squared reconstruction error among rank-k orthogonal projections.

The component directions are fitted parameters. Component scores are sample coordinates after projection. Explained variance describes the representation, not class discrimination.

### Variance retention

If component variances are [6,3,1], explained proportions are [60%,30%,10%]. Two preserve 90%; a 95% threshold requires all three. A two-component plot therefore need not retain a chosen 95% threshold.

### What PCA preserves

PCA extracts combinations of columns; it does not simply select original columns. It ignores labels. High retained variance is not a guarantee of high classification accuracy: a low-variance direction can distinguish classes.

PCA centers but does not automatically standardize. Standardizing first gives features comparable influence when units differ. Reducing dimensions can remove noise and reduce computation, but can also discard useful distinctions. Rotating features can particularly change how axis-aligned trees behave.

## Comparing results

Use the same held-out examples when comparing configurations within a dataset. Fit preprocessing only on the fitting partition; inside cross-validation, this means refitting it for each fold.

Use validation to select hyperparameters and test data to estimate the chosen procedure's performance. Selecting the maximum among many test scores introduces optimism. Better validation F1 also need not produce better accuracy on one finite test sample.
