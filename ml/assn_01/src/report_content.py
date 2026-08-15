from typing import List, Dict, Any

PROBLEM_STATEMENT: Dict[str, Any] = {
    "title": "Machine Learning Classification: Naive Bayes & Decision Trees",
    "course": "Machine Learning Lab - Assignment #1",
    "objectives": [
        (
            "Multi-Class & Binary Classification",
            "Construct and evaluate supervised machine learning models on standard UCI benchmark datasets.",
        ),
        (
            "Naive Bayes Exploration",
            "Implement and compare GaussianNB, MultinomialNB, and BernoulliNB variants across appropriate feature representations.",
        ),
        (
            "Decision Tree Analysis",
            "Construct CART decision tree classifiers comparing Gini Impurity and Shannon Entropy splitting criteria, and visualize resulting tree hierarchies.",
        ),
        (
            "Hyperparameter Optimization",
            "Execute 5-fold cross-validated grid search tuning to reach or exceed a target test accuracy of 90% to 100%.",
        ),
    ],
    "datasets": [
        {
            "name": "UCI Iris Plants Dataset",
            "samples": 150,
            "features": 4,
            "classes": "3 (Setosa, Versicolor, Virginica)",
            "task_type": "Multi-class Classification",
            "url": "https://archive.ics.uci.edu/ml/datasets/Iris/",
            "description": "Morphological measurements (sepal length/width, petal length/width) of three iris flower species.",
        },
        {
            "name": "UCI Wisconsin Breast Cancer (Diagnostic)",
            "samples": 569,
            "features": 30,
            "classes": "2 (Malignant, Benign)",
            "task_type": "Binary Classification (Imbalanced: 62.7% Benign, 37.3% Malignant)",
            "url": "https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)",
            "description": "Continuous cell nucleus features extracted from digitized fine needle aspirate (FNA) images of breast masses.",
        },
    ],
    "deliverables": [
        "1. Complete preprocessing pipeline with leak-free scaling and binarization.",
        "2. Performance metrics evaluation (Accuracy, Weighted Precision, Recall, F1-Score, and Confusion Matrix).",
        "3. High-resolution decision tree split diagrams highlighting Gini and Entropy metrics.",
        "4. Systematic hyperparameter tuning grid search with CV score and optimal parameter logging.",
        "5. Comprehensive discussion on mathematical formulations, assumptions, and comparative findings.",
    ],
}

DISCUSSION_TOPICS: List[Dict[str, Any]] = [
    {
        "topic": "1. Data Preprocessing & Leakage Prevention",
        "points": [
            (
                "Stratified Splitting",
                "Using stratify=y in 80/20 train_test_split ensures that training and test partitions maintain identical class proportions. This is vital for Breast Cancer (63% Benign / 37% Malignant) to avoid under-sampling minority classes in testing.",
            ),
            (
                "Leak-Free Transformations",
                "All scalers (MinMaxScaler) and discretization thresholds (np.median) are fit strictly on the training partition (X_train) and subsequently applied to X_test. Fitting transformations on the entire dataset would leak test distribution statistics into training.",
            ),
            (
                "Representation Matching",
                "MultinomialNB models non-negative feature counts (x_i >= 0), necessitating MinMaxScaler ([0, 1]). BernoulliNB models binary feature indicators ({0, 1}), where median thresholding provides a maximum entropy split (H = 1.0 bit) resistant to outliers.",
            ),
        ],
    },
    {
        "topic": "2. Naive Bayes Comparative Analysis & Assumptions",
        "points": [
            (
                "The Independence Assumption",
                "Naive Bayes assumes conditional feature independence: P(X|y) = prod P(x_i|y). Although real features in Breast Cancer (e.g., radius, area, perimeter) exhibit extreme collinearity, Naive Bayes performs well because classification depends only on relative probability rankings (argmax), not exact calibration.",
            ),
            (
                "GaussianNB vs MultinomialNB vs BernoulliNB",
                "GaussianNB naturally fits real-valued Gaussian features and achieves superior accuracy (~96-97% on Cancer). MultinomialNB performs adequately on normalized continuous data (~89-91%), while BernoulliNB captures coarse thresholded signals (~93-94%).",
            ),
            (
                "Smoothing Parameters",
                "Laplace smoothing (alpha) prevents zero posterior probabilities when a feature count is zero. For GaussianNB, var_smoothing adds a portion of max feature variance as a numerical floor against division by zero in near-constant features.",
            ),
        ],
    },
    {
        "topic": "3. Decision Tree Mechanics: Gini Impurity vs. Shannon Entropy",
        "points": [
            (
                "Splitting Criteria Comparison",
                "Gini Impurity (1 - sum p_i^2) measures misclassification probability, while Shannon Entropy (-sum p_i log_2 p_i) measures informational disorder in bits. Gini is computationally faster as it avoids logarithmic computations; both yield comparable tree topologies and accuracies (>93%).",
            ),
            (
                "Continuous Splitting & Overfitting",
                "The CART algorithm sorts continuous features and evaluates candidate thresholds at adjacent midpoints. Unconstrained trees easily overfit noisy boundary samples, highlighting the need for depth limits (max_depth) and minimum split constraints.",
            ),
            (
                "Axis-Aligned Partitioning",
                "Decision trees partition feature space via orthogonal hyperplanes (x_j <= t). Consequently, linear diagonal decision boundaries require deep, multi-step staircase approximations.",
            ),
        ],
    },
    {
        "topic": "4. Hyperparameter Optimization & Benchmark Results",
        "points": [
            (
                "Cross-Validated Grid Search",
                "5-fold cross-validation on X_train isolates hyperparameter selection from the test set, preventing hyperparameter data leakage. All tuned classifiers achieved or exceeded the target >= 90% benchmark on unseen test data.",
            ),
            (
                "Optimal Parameter Dynamics",
                "For Decision Trees, constraining max_depth (e.g., 3-5) and min_samples_split preserved generalization while preventing deep leaf memorization. For Naive Bayes, tuning alpha and var_smoothing stabilized variance across splits.",
            ),
        ],
    },
    {
        "topic": "5. Evaluation Metrics & Clinical Diagnosis Trade-offs",
        "points": [
            (
                "The Accuracy Paradox in Medical Diagnostics",
                "On imbalanced diagnostic datasets, a trivial baseline predicting only the majority class achieves deceptively high accuracy. In clinical cancer detection, False Negatives (predicting Benign when Malignant) are catastrophic.",
            ),
            (
                "Recall & F1-Score Priority",
                "High Recall (Sensitivity) on the Malignant class is the primary clinical requirement. The tuned classifiers achieved >95% Recall and F1-scores, ensuring reliable detection with minimal missed malignant cases.",
            ),
        ],
    },
]
