# Naive Bayes and decision trees

## Decision rule

Naive Bayes is generative: estimate a class prior and class-conditional feature distributions, then use Bayes' rule. The shared evidence denominator disappears when choosing the largest posterior:

```text
predicted class = argmax_c [log P(c) + log P(x | c)]
```

The important modeling choice is how to estimate P(x | c), not the normalization step.

## Naive Bayes

Estimating the joint likelihood of many features can require a large amount of data. Naive Bayes simplifies it by assuming features are independent **conditional on the class**:

```text
P(x1, x2, ... | class) ≈ P(x1 | class) × P(x2 | class) × ...
```

This does not say the features are independent across the whole dataset. Measurements can be related because they are influenced by a common class.

### Bayes example

Suppose two binary features have observed values [1,0].

| Quantity | Class A | Class B |
| --- | ---: | ---: |
| Prior | 0.4 | 0.6 |
| Probability feature 1 is 1 | 0.8 | 0.3 |
| Probability feature 2 is 1 | 0.5 | 0.2 |

```text
Score A = 0.4 × 0.8 × (1−0.5) = 0.160
Score B = 0.6 × 0.3 × (1−0.2) = 0.144
```

Choose A. Its normalized model posterior is 0.160/0.304 ≈ 0.526. Notice that the absence of feature 2 also contributes evidence.

Implementations add log likelihoods instead of multiplying many small values, avoiding numerical underflow without changing which class has the largest score.

### Observation models

| Variant | Assumption within each class | What is learned |
| --- | --- | --- |
| Gaussian | Each continuous feature has a bell-shaped distribution | Mean and variance per feature/class |
| Multinomial | Observations contain nonnegative counts across categories | Relative feature frequencies per class |
| Bernoulli | Each feature is binary | Probability of presence per feature/class |

Gaussian NB evaluates density: a continuous density is not the probability of one exact value and may exceed one. Multinomial NB is natural for word counts; applying it to scaled measurements is an approximation. Bernoulli NB explicitly models presence and absence, but thresholding continuous measurements loses magnitude.

### Smoothing

An event absent from training data should not necessarily be impossible. Otherwise one zero likelihood can eliminate a class regardless of other evidence. Additive smoothing adds pseudo-counts before estimating discrete probabilities. Its strength is controlled by **alpha**.

Gaussian **variance smoothing** stabilizes calculations when a class feature has very small variance. These are hyperparameters; the estimated probabilities, means and variances are learned parameters.

### Limits

Correlated features can count similar evidence repeatedly. Classification can still work while probabilities become overconfident. Good accuracy does not establish that the independence or distribution assumptions are true.

## Decision trees

A classification tree greedily partitions the feature space with axis-aligned thresholds. It chooses splits that reduce size-weighted child impurity; leaves estimate class proportions from the samples reaching them.

### Impurity

For class proportions p1, p2, ...:

```text
Gini   = 1 − sum(pk²)
Entropy = −sum(pk × log2(pk))
```

Pure nodes have zero impurity. A balanced binary node has Gini 0.5 and entropy 1 bit. For a split:

```text
improvement = parent impurity
              − left fraction × left impurity
              − right fraction × right impurity
```

Weighting matters because a small pure child should not outweigh a large mixed child.

### Split example

A parent contains 3 A and 3 B. A candidate split creates [3 A,1 B] and [0 A,2 B]. Their Gini impurities are 0.375 and 0.

```text
weighted child impurity = (4/6) × 0.375 + (2/6) × 0 = 0.25
improvement = 0.50 − 0.25 = 0.25
```

The tree compares candidate feature thresholds and chooses a high-improvement split. This is greedy: the best immediate choice does not guarantee the best complete tree.

### Complexity

| Hyperparameter | Conceptual effect |
| --- | --- |
| Maximum depth | Limits how many successive questions can be asked |
| Minimum split size | Requires enough examples before splitting a node |
| Minimum leaf size | Prevents tiny terminal groups |
| Pruning strength | Penalizes additional branches |
| Gini or entropy | Changes the measure used to evaluate splits |

Depth and thresholds are different things: maximum depth is chosen beforehand; actual split features and thresholds are learned.

A deep tree can memorize training accidents. Axis-aligned splits can also require many steps to approximate a diagonal boundary. Scaling usually matters much less for trees than for distance-based models because positive rescaling preserves feature order.

## Evaluation

Inspect per-class recall when error costs or class supports differ. Macro and support-weighted averages answer different questions. In single-label classification over all classes, weighted recall equals accuracy, so matching values are expected.

Use validation/CV for model selection and reserve test data for evaluation. Learned preprocessing must also be fitted within the validation boundary. NB probability estimates may be poorly calibrated despite good decisions; tree training accuracy can be misleading without complexity control.

## Compare the approaches

| Naive Bayes | Decision tree |
| --- | --- |
| Combines evidence under distribution assumptions | Builds conditional regions through thresholds |
| Few estimates can work well with limited data | Flexible interactions can be learned through branches |
| Correlation can distort probability estimates | Deep structures can overfit |
| Representation should suit the likelihood | Individual prediction paths are inspectable |
