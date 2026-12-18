# swf1

Similarity Weighted F1 (SW-F1) is F1 in which near-duplicate test items share one vote.
Use it next to F1 when a test set may contain repeated items, overlap with the training data, or padding.
The method is described in [the paper on arXiv](https://arxiv.org/abs/2612.26974).

```
pip install swf1
```

## Quick start

It works like the scikit-learn metrics. The one addition is `X`, the features of the test items, which shows which items look alike.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from swf1 import sw_f1_score

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X[:, :2], y, test_size=0.4, random_state=0)
y_pred = LogisticRegression().fit(X_train, y_train).predict(X_test)

print(round(f1_score(y_test, y_pred), 3))                  # 0.932
print(round(sw_f1_score(y_test, y_pred, X=X_test), 3))     # 0.93
```

Now 20 items that the model answers correctly are repeated 20 times each. F1 rises and SW-F1 stays in place:

```python
right = np.flatnonzero((y_test == 1) & (y_pred == 1))[:20]
rows = np.r_[np.arange(len(y_test)), np.repeat(right, 20)]

print(round(f1_score(y_test[rows], y_pred[rows]), 3))                     # 0.982
print(round(sw_f1_score(y_test[rows], y_pred[rows], X=X_test[rows]), 3))  # 0.93
```

## Functions

| Function | Like scikit-learn's |
|---|---|
| `sw_f1_score` | `f1_score` |
| `sw_precision_score` | `precision_score` |
| `sw_recall_score` | `recall_score` |
| `sw_accuracy_score` | `accuracy_score` |
| `similarity_weights` | gives a `sample_weight` for any metric |
| `effective_test_size` | how many equally weighted items the weights are worth |

`average`, `labels`, `pos_label` and `zero_division` have the same meaning as in scikit-learn.

## Several models on one test set

Compute the weights once and reuse them. Their sum counts the distinct cases in the test set.

```python
from sklearn.metrics import classification_report
from swf1 import effective_test_size, similarity_weights

weights = similarity_weights(X_test[rows])
score = sw_f1_score(y_test[rows], y_pred[rows], weights=weights)
report = classification_report(y_test[rows], y_pred[rows], sample_weight=weights)

print(len(rows), round(weights.sum()), round(effective_test_size(weights)))  # 628 207 241
```

The test set has 628 rows and about 207 distinct cases. The last number is the effective test size, which the paper reports with the score. It falls when some items are repeated more than others, and it stays at the number of rows when every item is repeated equally often.

## Choosing the similarity

| Data | Call | What it does |
|---|---|---|
| Numeric features | `kind="tabular"` (default) | standardizes features, width 0.02 |
| Embeddings of images or text | `kind="embedding"` | rows of unit length, width 0.2 |
| Anything else | `kind="precomputed"` | takes your own similarity matrix |

- The width is a multiple of the median distance between test items. The defaults merge near-copies only.
- A larger `width` also merges items that are merely alike, and the result becomes a different score.
- `X_train=...` standardizes with the training data, as in the paper.
- Missing values must be filled, and category columns encoded, before the call.

## Cross-validation

```python
from sklearn.model_selection import cross_val_score

def sw_f1(model, X, y):
    return sw_f1_score(y, model.predict(X), X=X)

scores = cross_val_score(LogisticRegression(), X[:, :2], y, scoring=sw_f1)
```

## When to use plain F1

If repeated items reflect how often those cases occur in practice, F1 remains the estimate of performance in use.
SW-F1 counts each distinct case once and suits the comparison of methods.

## Cost

Time grows with the square of the number of test items, and memory stays small. Above 5,000 items, the median distance is estimated from 500,000 random pairs with a fixed seed.

## Citation

If you use SW-F1, please cite the paper:

Fazlourrahman Balouchzahi, Grigori Sidorov and Ildar Batyrshin.
*Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation.*
arXiv:2612.26974, 2026. https://arxiv.org/abs/2612.26974

```bibtex
@misc{balouchzahi2026similarity,
  title         = {Similarity Weighted {F1}: How Similarity between Objects Affects Model Evaluation},
  author        = {Balouchzahi, Fazlourrahman and Sidorov, Grigori and Batyrshin, Ildar},
  year          = {2026},
  eprint        = {2612.26974},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.26974},
  url           = {https://arxiv.org/abs/2612.26974}
}
```

Code and results of the paper: https://github.com/fazlfrs/similarity-weighted-f1

MIT license.
