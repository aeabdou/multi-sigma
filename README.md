# Multi Sigma

Multi Sigma is a multiple imputation method for continuous variables. It fills the missing values of a column several times, and gives each record imputed values whose spread follows the noise predicted for that record. This keeps the variance of the completed data close to the true variance, overall and within subgroups.

The method fits two neural networks on the records where the column is observed. The mean network predicts the value of the column. The sigma network predicts the size of the noise around that prediction. An imputed value is the predicted mean plus a residual drawn from the observed records and scaled by a weight that comes from the predicted noise of the record. With a lower bound, such as zero for income or consumption, no imputed value falls below the bound.

## Installation

```
pip install multi-sigma
```

This also installs the libraries it needs. The function was tested with Python 3.13, NumPy 2.5, pandas 3.1, scikit-learn 1.9 and TensorFlow 2.21.

## Use

```python
from multi_sigma import multi_sigma

completed = multi_sigma(df, y="income")
```

`completed` is a list of 20 completed data frames, one per imputation. Analyse each one and combine the results with Rubin's rules.

The data are passed the way they are passed to a model such as XGBoost, and `y` says what to impute.

```python
multi_sigma(df, y="income")              # one column of a data frame, by its name
multi_sigma(df, y=["income", "rent"])    # two or more columns, by a list of names
multi_sigma(df, y="all")                 # every continuous column that has missing values
multi_sigma(X, y)                        # X holds the predictors, y is the column to impute
multi_sigma(X, Y)                        # the same with two or more columns in Y
multi_sigma(arr, y=3)                    # one NumPy array with everything, the column at position 3
```

`df`, `X`, `y` and `Y` can be pandas objects or NumPy arrays. With names, the predictors are every other column of the data frame, or the columns listed in `x`. With `X` and `y` passed separately, the predictors are the columns of `X`.

A column to impute must be continuous, which means here that it holds numbers and has more than 10 different values. Predictors must hold numbers, so a text column has to be turned into 0/1 columns first.

## The method

Three settings choose the method.

| Setting | Default | Meaning |
|---|---|---|
| `bounded` | `True` | The column has a lower bound and no imputed value falls below it. With `False` imputed values can be negative. |
| `lower_bound` | `0` | The lower bound when `bounded` is `True`. |
| `normalization` | `"self"` | `"self"` gives the self-normalized weights and `"observed"` the observed-normalized weights. |

The default is MS-SN, bounded Multi Sigma with self-normalized weights. `normalization="observed"` gives MS-ON. When several columns are imputed, `bounded` and `lower_bound` can be a dictionary with a value for each column.

```python
multi_sigma(df, y=["income", "savings"], bounded={"savings": False})
```

Other settings are `reps`, the number of imputations (20 by default), and `seed` and `draw_seed`, which make the results repeatable.

## Buckets of residuals

By default, all records draw their residuals from one pool. With `buckets=True`, each record draws only from the residuals of records whose predicted noise is close to its own. The pool is divided by predicted noise into buckets of about equal size, and records with the same predicted noise stay in the same bucket. The residuals of every bucket are centered at zero and rescaled to the variance of the full pool, so the buckets differ in shape and not in variance.

```python
multi_sigma(df, y="income", buckets=True)                 # the function sets the number of buckets
multi_sigma(df, y="income", buckets=True, n_buckets=5)    # five buckets
```

When `n_buckets` is not given, the number of buckets is the size of the pool divided by 200, at most 10, so every bucket has at least 200 residuals. A pool of fewer than 400 residuals cannot be divided this way. The function then runs without buckets and gives a warning. With the default settings this happens when the column is observed in fewer than about 1,100 records. After the run, `completed.info["income"]` holds the average number of buckets (`mean_buckets`) and the average number of residuals in a bucket (`mean_bucket_size`).

## Missing values in the predictors

A record is used whatever predictors it is missing. A missing predictor value gets the average of that predictor, and a 1/0 column marks where it was missing, so the networks learn not to rely on it there.

Some predictors are dropped, with a warning that names each one and gives the reason. The training records are those where the column to impute is observed, and the prediction records are those where it is missing. The training bar is the smaller of 100 and half the number of training records. The prediction bar is the smaller of 100 and half the number of prediction records. A predictor is dropped when one of these is true.

1. It is observed in fewer training records than the training bar.
2. It is missing in every prediction record.
3. It is missing in fewer training records than the training bar, and the number of prediction records where it is missing is at or above the prediction bar.
4. It is missing in no training record and in at least one prediction record.

The 100 can be changed with `min_records`.

## What comes back

A list with one item per imputation. With names, each item is the completed data frame or array. With `X` and `y` passed separately, each item is the completed `y`. Missing values of the predictors are not filled. `completed.info` holds, for every imputed column, the number of records imputed, their predicted means and what was done with predictors that have missing values.

## How to cite

If you use Multi Sigma, please cite the paper.

Abdou, A. E. (2026). Multi Sigma: A Practical Approach to Preserving Subgroup Variances in Multiple Imputation. Working paper.

```bibtex
@unpublished{abdou2026multisigma,
  author = {Abdou, Ahmed E.},
  title  = {Multi Sigma: A Practical Approach to Preserving Subgroup Variances in Multiple Imputation},
  note   = {Working paper},
  year   = {2026}
}
```

The **Cite this repository** button on the right of this page gives the same citation in other formats.

## License

MIT License. See `LICENSE`.
