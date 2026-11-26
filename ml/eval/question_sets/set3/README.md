# Set 3 · Clustering

[Original question](question.png)

## Question

Apply K-means, hierarchical clustering with a dendrogram and DBSCAN to User Knowledge Modeling. Evaluate with silhouette, Calinski–Harabasz and Davies–Bouldin.

All three methods and all three measures are included. A shared PCA plot and Ward dendrogram illustrate the results.

## Data

The Excel workbook includes Information, Training_Data and Test_Data sheets. This is descriptive clustering of all observations, so the two data sheets are combined. The five explicit predictors are:

| Feature | Meaning |
| --- | --- |
| STG | Study time for the goal material |
| SCG | Repetition of goal material |
| STR | Study time for related material |
| LPR | Performance on related material |
| PEG | Performance on goal material |

UNS is a knowledge-level category. It is not a predictor. Extra annotation and empty spreadsheet columns are also excluded. For K-means and Ward, four groups are supplied as a benchmark choice informed by the four known levels, not discovered by optimizing scores against UNS.

## Geometry

Standardization makes feature scales comparable. It changes the geometry and is an explicit modeling choice. All methods fit and score the same five-dimensional representation.

K-means alternates nearest-center assignment and mean updates, minimizing squared distance. Ten restarts reduce dependence on one initialization, but do not guarantee a global optimum.

Ward begins with individual observations and greedily merges the groups producing the smallest increase in within-group SSE. Merges are irreversible. Cutting at four groups gives the compared partition. Its dendrogram records the hierarchy rather than prediction accuracy.

DBSCAN defines groups through connected dense neighborhoods rather than a supplied k. eps=0.8 and min_samples=5 are explicit settings on standardized features. Gray crosses mark noise. Internal metrics exclude noise and coverage reports the retained proportion; a score on a small subset cannot be interpreted as full-population quality. If fewer than two retained groups exist, the affected scores remain NaN.

## Scores

For silhouette, a is mean distance within the current cluster and b is the smallest mean distance to another cluster:

```text
silhouette = (b−a) / max(a,b)
```

Higher values indicate stronger compactness/separation under this geometry. Values near zero suggest ambiguous boundaries and negative values suggest a closer alternative group.

Davies–Bouldin compares within-group scatter with between-center distance, averaging unfavorable ratios. Lower is preferable. It need not rank partitions identically to silhouette.

Calinski–Harabasz compares between-group with within-group dispersion, accounting for group and sample counts. Larger values are preferred for this geometric criterion.

These are internal scores: neither uses UNS. A geometrically strong partition need not recover the educational categories. The three methods are compared using every measure listed in the question.

## Visualization

PCA supplies one two-dimensional projection shared by all panels. Its retained variance is displayed; fitting and scoring still use all five features. Cluster colors/IDs have arbitrary names across methods.

The dendrogram height is Ward linkage distance. Large merge-height jumps can suggest a useful cut, but do not prove the correct number of clusters.

## Observed results

K-means has better silhouette (0.1724), CH (79.74) and DB (1.5864) than Ward on the full population. DBSCAN has silhouette 0.2939 and DB 1.0037 on only 22.33% coverage, returning five retained groups. That exclusion makes its apparent advantage unsuitable for a direct full-population ranking; its CH is also lower. The selected eps is an explicit example, not a search optimum.

## Source

[User Knowledge Modeling](https://archive.ics.uci.edu/dataset/257/user+knowledge+modeling), by Kahraman, Colak and Sagiroglu. The original workbook is retained in data. Reading its legacy xls format requires xlrd; a pandas deprecation warning about that engine does not change the values used here.
