# Viva Voce & Technical Defense Guide - Machine Learning Assignment #1

**Project**: Naive Bayes (Gaussian, Multinomial, Bernoulli) & Decision Trees (CART: Gini & Entropy)  
**Datasets**: UCI Iris Plants & UCI Wisconsin Breast Cancer Diagnostic  
**Target Benchmark**: >= 90% Test Accuracy across all tuned models

---

## 1. Data Preprocessing & Pipeline Traps

### 1.1 Stratified Train-Test Split (`stratify=y`)

- **Purpose**: Guarantees identical class distribution P(y=c) between training (80%) and testing (20%) sets.
- **Why Critical for Breast Cancer**: The Breast Cancer dataset is imbalanced (62.7% Benign vs 37.3% Malignant). A random unstratified split risks under-sampling Malignant instances in the test set, skewing evaluation.

### 1.2 Scaling & Binarization Rationales

- **GaussianNB ("raw")**: Assumes continuous features follow a Gaussian bell curve N(mu, sigma^2). Linear scaling does not change probability density ratios.
- **MultinomialNB ("minmax")**: Models count frequencies (x_i >= 0). Negative z-scores from standard scaling break probability log-likelihood math (ln theta). MinMaxScaler maps features strictly to [0, 1].
- **BernoulliNB ("binarized")**: Models binary presence/absence (x_i in {0, 1}). Features are thresholded using the column-wise median of X_train:
  - **Outlier Robustness**: Median has a 50% breakdown point (unaffected by extreme values).
  - **Maximum Entropy Split**: Produces an equal 50/50 distribution of 0s and 1s on training data (H(X_i) = 1.0 bit), maximizing information content.

### 1.3 Prevention of Data Leakage

- **Scaler & Threshold Separation**:
  - `scaler.fit_transform(X_train)` and `scaler.transform(X_test)`: Min/Max bounds are learned **strictly** from X_train.
  - `np.median(X_train, axis=0)`: Thresholds are computed **strictly** from X_train.
- **Out-of-Bounds Test Samples**: If a test sample has value x_test > max(X_train), MinMaxScaler produces x > 1.0. For MultinomialNB, use `MinMaxScaler(clip=True)` to prevent negative values if test samples fall below min(X_train).

---

## 2. Naive Bayes: Mathematics & Deep Intricacies

### 2.1 Bayes' Theorem & Conditional Independence

$$\hat{y} = \arg\max_{c} \left[ \ln P(y = c) + \sum_{i=1}^d \ln P(x_i \mid y = c) \right]$$

- **The Naive Assumption**: P(X | y=c) = prod\_{i=1}^d P(x_i | y=c) (features are conditionally independent given class y).
- **Why NB Works Despite Feature Correlation**: In Breast Cancer, features like mean radius, mean perimeter, and mean area are strongly correlated. NB succeeds because classification depends only on **rank ordering (argmax)** of probabilities, not exact likelihood calibration. Estimating O(C \* d) parameters yields low variance.

### 2.2 GaussianNB & `var_smoothing`

$$P(x_i \mid y = c) = \frac{1}{\sqrt{2\pi (\sigma_{c,i}^2 + \epsilon)}} \exp\left(-\frac{(x_i - \mu_{c,i})^2}{2(\sigma_{c,i}^2 + \epsilon)}\right)$$

- `var_smoothing`: Adds a small portion of the largest feature variance (epsilon = var_smoothing \* max(sigma^2)) to all variances to prevent division by zero for near-constant features.

### 2.3 MultinomialNB & Laplace Smoothing (alpha)

$$\hat{\theta}_{c,i} = \frac{N_{c,i} + \alpha}{N_c + \alpha \cdot d}$$

- **Zero-Frequency Problem**: If feature i never appears in class c (N*{c,i} = 0), then theta*{c,i} = 0 => ln(0) = -infinity, wiping out the entire posterior score.
- **Bayesian Interpretation**: Laplace smoothing (alpha=1) is the exact **Maximum A Posteriori (MAP)** estimate using a uniform Dirichlet prior Dir(alpha+1).

### 2.4 BernoulliNB vs MultinomialNB

- **MultinomialNB**: Ignores absent features (x_i = 0).
- **BernoulliNB**: Explicitly penalizes feature absence through (1 - p\_{c,i})^(1 - x_i).

### 2.5 Log-Sum-Exp Numerical Stability

- Multiplying 30 small probabilities leads to floating-point underflow (0.000...0 -> 0.0). We sum log-likelihoods instead: ln P(y) + sum ln P(x_i|y).

---

## 3. Decision Trees: Mathematics & Boundary Intricacies

### 3.1 Gini Impurity vs. Shannon Entropy

- **Gini Impurity**: I*G(S) = 1 - sum*{k=1}^K p_k^2
  - **Binary Max (K=2)**: I_G = 0.5
  - **Multi-class Max (Iris K=3)**: I_G = 1 - 1/3 = 2/3 approx 0.667
  - **Speed**: Computationally faster (avoids logarithms).
- **Shannon Entropy**: H(S) = -sum\_{k=1}^K p_k log_2 p_k in [0, log_2 K]
  - Measures disorder in bits.

### 3.2 Continuous Feature Splitting (CART Algorithm)

1. Sort unique values of continuous feature X_j: v_1 < v_2 < ... < v_N.
2. Evaluate split midpoints: t*r = (v_r + v*{r+1}) / 2.
3. Pick split threshold (j*, t*) that maximizes Information Gain: Delta I = I(S) - (|S_L| / |S|) I(S_L) - (|S_R| / |S|) I(S_R).

### 3.3 Limitations of Decision Trees

- **Axis-Aligned Splits**: CART splits features perpendicular to coordinate axes (X_j <= t). If the true boundary is diagonal (X_1 + X_2 = c), CART requires an exponential staircase of splits to approximate it.

### 3.4 Overfitting & Cost-Complexity Pruning (CCP)

- **Pre-Pruning**: Setting `max_depth`, `min_samples_split`, `min_samples_leaf`.
- **Post-Pruning (`ccp_alpha`)**: Minimizes cost-complexity objective:
  R_alpha(T) = R(T) + alpha \* |T|
  where R(T) is misclassification rate and |T| is the number of terminal leaf nodes.

---

## 4. Evaluation & Clinical Metrics

### 4.1 Why Precision, Recall, and F1 Matter

- **Accuracy Fallacy**: On imbalanced data (e.g. 95% Benign, 5% Malignant), a dummy classifier predicting 100% Benign gets 95% accuracy but is **clinically fatal**.
- **False Negatives in Cancer**: Predicting Benign when the patient has Malignant cancer is catastrophic. High **Recall (Sensitivity)** for Malignant class is the primary clinical objective.

---

## 5. Top 15 Professor Viva Questions & Answers

#### Q1: Why did you use `MinMaxScaler` for `MultinomialNB` instead of `StandardScaler`?

> **Answer**: `MultinomialNB` evaluates multinomial probability distributions over feature counts (x_i >= 0). `StandardScaler` produces negative z-scores, which are mathematically invalid as feature counts and cause `MultinomialNB` to fail. `MinMaxScaler` bounds features into [0, 1].

#### Q2: How did you avoid data leakage in scaling and binarization?

> **Answer**: All transformation parameters — `MinMaxScaler` bounds (min, max) and `BernoulliNB` binarization thresholds (medians) — were computed **strictly from `X_train`**. `X_test` was transformed using `X_train` parameters without re-fitting.

#### Q3: What is the benefit of using `stratify=y` in `train_test_split`?

> **Answer**: It ensures that the proportions of target classes in the training and testing sets match the original dataset, preserving class balance for small or imbalanced datasets like Breast Cancer.

#### Q4: What is the Naive Bayes conditional independence assumption?

> **Answer**: It assumes that all features X_i are conditionally independent given the class label y: P(X_1, X_2 | y) = P(X_1 | y) \* P(X_2 | y).

#### Q5: If features in Breast Cancer (like radius and area) are strongly correlated, why does Naive Bayes still perform well?

> **Answer**: Naive Bayes classification relies on finding the maximum posterior probability (argmax). Even if probability values are uncalibrated due to correlation, the relative rank order of probabilities across classes often remains correct.

#### Q6: What is the Laplace smoothing parameter (alpha), and what happens if alpha = 0?

> **Answer**: alpha adds pseudo-counts to feature frequencies to prevent zero probabilities. If alpha=0 and a feature never appears in a class during training (N\_{c,i}=0), P(X_i|y=c)=0, making the entire posterior probability zero regardless of other strong evidence.

#### Q7: What is the purpose of `var_smoothing` in `GaussianNB`?

> **Answer**: It adds a small portion of the largest feature variance to all variances, acting as a variance floor to prevent division by zero or numerical instability when a feature has near-zero variance within a class.

#### Q8: What is the mathematical difference between Gini Impurity and Entropy?

> **Answer**: Gini impurity is 1 - sum p_i^2, measuring the probability of misclassifying a randomly chosen element. Entropy is -sum p_i log_2 p_i, measuring informational disorder in bits. Gini is faster as it avoids logarithmic computations.

#### Q9: What is the maximum possible value of Gini Impurity for binary vs 3-class problems?

> **Answer**: For binary classification (K=2), max Gini is 0.5. For 3-class classification (K=3, like Iris), max Gini is 1 - 1/3 = 2/3 approx 0.667.

#### Q10: How does a Decision Tree split continuous numeric features?

> **Answer**: It sorts unique feature values, evaluates candidate split thresholds at midpoints between adjacent values, computes the Information Gain / Gini reduction for each midpoint, and selects the threshold that maximizes impurity reduction.

#### Q11: What is the main structural weakness of Decision Trees?

> **Answer**: Decision trees make axis-aligned splits (X_j <= t). They struggle with linear diagonal decision boundaries (X_1 + X_2 = c), requiring deep staircase trees to approximate diagonal lines.

#### Q12: What is the difference between Pre-Pruning and Post-Pruning?

> **Answer**: Pre-pruning stops tree growth early using stopping rules (`max_depth`, `min_samples_split`). Post-pruning lets the tree grow fully and then prunes subtrees that add insufficient value using cost-complexity regularization (`ccp_alpha`).

#### Q13: Why is accuracy alone insufficient for evaluating the Breast Cancer dataset?

> **Answer**: Breast Cancer has class imbalance (63% Benign). A model could achieve 63% accuracy by predicting Benign for everything. In medical diagnosis, False Negatives (missing Malignant cancer) are dangerous, so **Recall (Sensitivity)** and **F1-Score** are critical.

#### Q14: Why must `GridSearchCV` be fit on `X_train` only?

> **Answer**: If `GridSearchCV` is fit on the full dataset X, hyperparameter selection is influenced by test set samples, causing hyperparameter data leakage and overly optimistic performance estimates.

#### Q15: How do `GaussianNB` and `Logistic Regression` differ fundamentally?

> **Answer**: `GaussianNB` is a **generative** model that learns the joint distribution P(X, Y) = P(X|Y)P(Y). `Logistic Regression` is a **discriminative** model that directly estimates the conditional probability P(Y|X). Generative models converge faster with fewer training samples, but discriminative models generally achieve lower asymptotic error when data is abundant.
