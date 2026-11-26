# Set 2 · Hidden Markov models

[Original question](question.png)

## Question

Apply GaussianHMM and MultinomialHMM to Room Occupancy Estimation and Pedestrians in Traffic. Compare accuracy, precision, recall and F-score in a table.

## Task definitions

Room Occupancy has a ground-truth count column. Its task here is to estimate the count at the end of five consecutive sensor observations.

The pedestrian data contains trajectories and orientations but no obvious classification target corresponding to the question. `oid` identifies a track. `other_class` describes surrounding agents, not the current pedestrian's target class.

This solution therefore declares an **illustrative derived task**: classify whether next-step speed exceeds 0.5 m/s. The threshold is a chosen task definition, not an official annotation or a value tuned on test performance. The final observation of a track has no following position and cannot receive this label. History/current position and orientation are predictors; future position creates the label only.

If the examiner supplies a target, replace this definition. There is no unique official classification solution to an unspecified target.

## Temporal evaluation

Occupancy is split chronologically, 80% earlier and 20% later. Pedestrians are split by whole track ID so the same track cannot appear in both partitions. These protocols evaluate different generalization conditions and need not balance classes.

Five-step nonoverlapping windows are formed after splitting. Windows never cross dates, tracks or large gaps. The gap limits are explicit sampling assumptions: 90 seconds for occupancy and one second for pedestrians. A window's target is its endpoint's label; transitions inside an occupancy window are allowed.

## One HMM per class

An HMM learns an initial-state distribution, transition probabilities and emission distributions. The state count is a hyperparameter; latent states are different from output classes.

To classify, fit a model to training windows of each class and compare:

```text
score(class) = sequence log likelihood + log class prior
```

Forward likelihood sums over latent paths. Viterbi instead finds one best path. Baum–Welch estimates parameters through expectation-maximization. Concatenated independent windows need explicit lengths so transitions are not learned across window boundaries.

## Observation models

| Variant | Representation |
| --- | --- |
| GaussianHMM | Standardized continuous sensor/coordinate vectors |
| MultinomialHMM | One-hot low/middle/high bin of the first selected predictor |

The first-feature quantization keeps the discrete vocabulary small and easy to reconstruct. It discards information; this comparison changes both emission family and representation. It cannot isolate only the effect of Gaussian versus multinomial likelihoods.

A one-trial multinomial observation has one count in its observed category. Its integer bin index is used to select a one-hot vector. Imputation, scaling and quantile thresholds are fitted on training observations only.

## Interpretation

The table reports weighted metrics, window counts and majority-class baseline accuracy. A dominant class can make accuracy look strong even with zero minority recall. Check the per-class reports and the training/test class sets.

HMM fitting can reach local solutions or emit convergence warnings. The notebook retains these warnings. A completed run is not a guarantee of statistical convergence or deployment suitability.

## Observed results

GaussianHMM reaches 93.81% occupancy accuracy versus the 86.39% majority baseline; MultinomialHMM reaches 72.52%. For the derived pedestrian task, MultinomialHMM reaches 95.62%, exactly the majority baseline, while GaussianHMM reaches 89.38%. The multinomial pedestrian result therefore does not demonstrate useful minority detection. Gaussian occupancy fitting also emits a convergence warning, retained in the notebook.

## Sources

[Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation), [Pedestrians in Traffic](https://archive.ics.uci.edu/dataset/536/pedestrian+in+traffic+dataset). Original CSVs are copied into this set's data folder from the verified UCI downloads. The pedestrian next-motion target is introduced by this solution.
