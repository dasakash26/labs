# Clustering

## Objectives

Clustering methods differ in what they optimize or define: representative distance, a merge hierarchy, or density connectivity. Agreement with known classes is an external assessment, not generally their training objective. Supplying k=3 uses benchmark prior knowledge rather than estimating the group count.

## Geometry

Scaling changes the geometry of a distance-based problem. Standardization prevents units alone from dominating Euclidean distance, but equalized marginal variances are still a modeling choice. Correlated features can overweight a common direction even after standardization. Choose a distance and representation that suit the application.

## K-means

### Objective and updates

Represent each group by a mean and minimize within-cluster squared distance:

```text
SSE = sum over groups and their points of ||point − group mean||²
```

Alternate two steps: assign every point to its nearest center, then update each center to its assigned mean. Each step minimizes the objective with the other part fixed, so SSE does not increase in exact arithmetic. The procedure can settle at a local optimum.

Why the mean? Differentiating the sum of squared distances with respect to a center gives zero at the average. It is the representative matched to this objective.

### K-means example

For [1,2,8,9], centers starting at 1 and 8 give groups [1,2] and [8,9]. Updating gives centers 1.5 and 8.5. Assignments then stay the same, and SSE is four contributions of 0.5², totaling 1.

### K-means settings

| Choice | Effect |
| --- | --- |
| k | Desired group count; larger k can fragment meaningful groups |
| Initialization | Determines the starting point of the search |
| Restart count | Repeats initialization and retains the lowest-SSE fit |
| Iteration limit | Caps update rounds |
| Tolerance | Determines how small a change is enough to stop |

Centers and assignments are fitted outputs, not hyperparameters. Lower SSE alone cannot choose k: sufficiently many groups can make SSE very small. K-means favors compact geometry and can struggle with outliers, curved shapes and unequal densities.

## K-means++

K-means++ changes initialization rather than the mean-update algorithm. Choose a first center randomly. Favor subsequent centers in proportion to squared distance from the nearest selected center.

This spreads centers across the data. It is probabilistic, not simply “choose the farthest point,” and does not guarantee the global optimum. Restarts can still help. Scikit-learn uses a greedy variant that evaluates candidate centers.

## Bisecting K-means

Start with one group, choose a group to split, divide it using two-cluster K-means, and repeat until k groups exist. For k=3, the group count evolves 1 → 2 → 3.

The split-selection strategy matters. Greatest SSE selects a dispersed group; greatest sample count selects the largest group. Each binary split also has initialization and stopping choices. The resulting partition depends on the sequence of splits, unlike ordinary K-means updating all k centers together.

## PAM and medoids

A medoid restricts the representative to an observed sample. For [1,2,10], the Euclidean medoid is 2 while the squared-error mean is about 4.33: both the objective and the feasible representatives differ.

PAM minimizes total distance to the nearest medoid. Starting from selected medoids, evaluate exchanges with non-medoid points and accept improving swaps. Stop when no permitted swap improves the objective or the iteration limit is reached. A local optimum is still possible.

The important hyperparameters are medoid count, distance metric, initialization and iteration budget. Medoids can be more resistant to extreme values than squared-error means, but robustness depends on the data and metric.

PAM's Euclidean distance objective is not the centroid SSE later used as a common evaluation measure. Different algorithms need not optimize the same quantity.

## Hierarchical clustering

Agglomerative clustering starts with one group per sample and repeatedly merges groups. The sequence gives a hierarchy, visualized by a dendrogram. Earlier merges are not undone.

| Linkage | How it compares two groups |
| --- | --- |
| Single | Closest pair across groups |
| Complete | Farthest pair across groups |
| Average | Average pairwise distance |
| Ward | Increase in within-group SSE caused by merging |

Ward uses Euclidean geometry. Its merge cost depends on both group sizes and center distance:

```text
increase in SSE = (nA × nB)/(nA+nB) × ||meanA−meanB||²
```

Thus it is not simply “merge the closest centers.” Choose a final group count or a distance threshold to cut the hierarchy. A large jump in merge height can suggest a cut; it does not establish a unique correct cluster count.

## DBSCAN

### Density connectivity

Choose a radius eps and minimum neighborhood support. A **core point** has enough nearby points, including itself. A **border point** lies near a core but lacks enough neighbors to be core. Points not assigned to dense groups are **noise**.

Groups expand through connected core neighborhoods. This permits curved shapes without specifying k. A cluster can extend far beyond eps through a chain: eps is a neighborhood radius, not maximum cluster diameter.

### DBSCAN example

For [0,0.1,0.2,5], take eps=0.15 and minimum samples=3. The point 0.1 has three neighbors including itself, so it is core. Points 0 and 0.2 are border points; 5 is noise.

### DBSCAN settings

| Choice | Effect |
| --- | --- |
| eps | Too small may reject many points; too large may merge separate groups |
| Minimum samples | Larger values require stronger support for core status |
| Distance metric | Defines which samples are neighbors |

One global radius can struggle with varying densities. Noise is an algorithm's judgment under these settings, not a new ground-truth class.

## OPTICS

OPTICS explores density structure through a point ordering and reachability distances. A point's core distance reflects how far it must reach for the required neighborhood support. Reachability through a core predecessor is the larger of that core distance and the distance to the new point.

A reachability plot often shows dense regions as valleys. Cluster extraction identifies groups from that structure rather than requiring one DBSCAN radius for the entire result.

Important choices include minimum samples, maximum explored radius, minimum group size and extraction method. Xi extraction uses changes in reachability; larger xi requires steeper changes. DBSCAN-style extraction is another option. OPTICS still requires choices and does not automatically recover known categories.

## Evaluating groups

### Agreement with reference labels

Cluster names are arbitrary. [0,0,1,1] and [1,1,0,0] describe identical partitions. Evaluation should recognize that.

| Measure | Concept |
| --- | --- |
| RI | Agreement about whether each sample pair is together or apart |
| ARI | Pair agreement adjusted for chance |
| MI | Shared information between cluster and reference labels |
| AMI | Mutual information adjusted for chance |
| NMI | Mutual information normalized using label entropies |

ARI and AMI have chance-level baselines near zero under their random models and can be negative. Perfect partition agreement gives one. Raw MI is not bounded by one. NMI normalizes scale rather than correcting for chance. Many apart/apart pairs can make unadjusted RI look reassuring.

### Geometry without reference labels

For a point, let a be mean distance within its group and b the minimum mean distance to another group. Silhouette is `(b−a)/max(a,b)`. It rewards compact, separated geometry; non-convex density-connected groups may be meaningful despite a weaker silhouette.

Calinski–Harabasz is `[SSB/(k−1)] / [SSE/(n−k)]`, comparing between/within dispersion per degree of freedom. Davies–Bouldin summarizes unfavorable ratios of within-group scatter to center separation. Higher silhouette/CH and lower DB generally indicate more favorable geometry, not necessarily better agreement with application categories.

### Cohesion and separation

SSE measures squared distance to group means. SSB measures size-weighted squared distance of those means from the overall population mean. For the same population:

```text
SST = SSE + SSB
```

For [1,2] and [8,9], SSE=1, SSB=49 and SST=50. Within-group compactness and between-group separation are complementary parts of total variation.

### Noise and coverage

Coverage is the fraction assigned to groups. Excluding noise changes the population being measured. A high silhouette over 20% of the data does not summarize the other 80%. External agreement and geometric scores need an explicit noise policy.

The experiment includes noise in reference-label comparisons and excludes it from geometric scores and centroid sums. One group, no groups, or one group per sample makes some internal scores unavailable. An unavailable score is not zero quality.

## Interpreting a projection

PCA finds orthogonal directions retaining high feature variance. Plotting two components makes high-dimensional groups visible, but can lose distinctions. A 2D overlap can hide separation in omitted directions, and a visually clean projection cannot prove reference-label agreement.

Fit all plotted methods in the same feature space and display them through the same projection to make visual comparisons meaningful. Colors identify group IDs within each panel; they need not identify the same category across methods.

## Choosing a method

Choose a definition of similarity, then consider group shape, outliers, density, desired group count, interpretability and computation. Assess geometry, reference-label agreement when available, coverage and stability together. A seed controls repeatability, not correctness; one attractive score cannot settle every tradeoff.

## References

Algorithm options: [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html) and [kmedoids](https://python-kmedoids.readthedocs.io/en/stable/).
