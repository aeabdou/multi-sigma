"""
Multi Sigma imputation.

How to call it. multi_sigma imputes the missing values of one or more continuous columns. The data are passed the
way they are passed to a model such as XGBoost, and y says what to impute.
    multi_sigma(df, y="income")              one column of a data frame, by its name
    multi_sigma(df, y=["income", "rent"])    two or more columns, by a list of names
    multi_sigma(df, y="all")                 every continuous column that has missing values
    multi_sigma(X, y)                        X holds the predictors and y is the column itself, with its missing values
    multi_sigma(X, Y)                        the same with two or more columns in Y
    multi_sigma(arr, y=3)                    one NumPy array with everything, the column at position 3
df, X, y and Y are pandas objects or NumPy arrays. A NumPy array is read as a data frame whose column names are the
positions 0, 1, 2 and so on, so y and x are then positions. A list is always read as names or positions. A column
passed as data must be a pandas object or a NumPy array. To impute a column whose name is all, pass ["all"].

The columns to impute. For each column, the records where it is observed are the training data and the records where
it is missing are the prediction records. A column to impute must be continuous, which means here that it holds
numbers and has more than 10 different values. If it is not, the function stops with an error that names the column.
With y="all" this holds for every column that has missing values. A named column without a missing value is skipped
with a warning.

The predictors. With names, the predictors of a column are every other column of the data frame, or the columns
listed in x. With X and y passed separately, the predictors are the columns of X, or those of them listed in x. A
predictor must hold numbers. A text column gives an error that names it, and it has to be turned into 0/1 columns
first. A predictor may have missing values (see Missing values in the predictors).

Several columns. Each column is imputed on its own, by its own two networks. Another column to impute that is among
the predictors is used like any predictor, with its observed values and with its missing values handled as below.
Imputed values of one column are never used to impute another, so the order of the columns does not matter. For a
record that is missing two of the columns, each of the two values is drawn without looking at the other.

What comes back. A list with one item per imputation, reps of them (20 by default). Each item is the thing that had
the missing values, with them filled. With names it is the completed data frame, or the completed array. With X and y
it is the completed y. Missing values of the predictors are not filled. The list also has .info, which holds for
every imputed column what impute_column reports for it (see below), the number of records imputed and the predicted
mean of each of them from the full-data fit.

impute_column. Multi Sigma for one column, with the training data (base_df) and the prediction records (target_df)
passed as two data frames. It returns the imputed values of the prediction records, one column per imputation, and
their predicted means. multi_sigma calls it once for every column to impute. The tests of the paper have this form, a
training table and a held-out table, so they are rerun with impute_column.

The method. Three settings choose it.
    bounded          True by default. The outcome has a lower bound and no imputed value falls below it. False is for
                     an outcome without a lower bound, and imputed values can then be negative.
    lower_bound      The lower bound of the outcome when bounded is True, 0 by default. No observed outcome may be
                     below it. It is not used when bounded is False.
    normalization    "self", the default, gives the self-normalized weights and "observed" the observed-normalized
                     weights (see The weights).
The four methods they give
    bounded=True,  normalization="self"        MS-SN, bounded Multi Sigma with self-normalized weights. The default.
    bounded=True,  normalization="observed"    MS-ON, bounded Multi Sigma with observed-normalized weights.
    bounded=False, normalization="self"        Multi Sigma without a bound, with self-normalized weights.
    bounded=False, normalization="observed"    Multi Sigma without a bound, with observed-normalized weights.
In multi_sigma, bounded and lower_bound are one value for every column, or a dictionary with a value for each column,
because columns can have different bounds. A column that is not in the dictionary takes the default.

Missing values in the predictors. A record is used whatever predictors it is missing. Each predictor is standardized
with the average and the SD of its observed values in the training data, and a missing cell then gets 0, which is that
average. Take income as the predictor. Two bars decide whether income is kept. The training bar is the smaller of
min_records (100 by default) and half the number of training records. The prediction bar is the smaller of min_records
and half the number of prediction records. Dropped means that the run goes without income for all records, with a
warning that gives the reason and the number of records where income is missing. Income is dropped when one of these
is true. They are checked in this order.
    1. Income is observed in fewer training records than the training bar. That is too few for the networks to learn
       what income does.
    2. Income is missing from all of the prediction records. The model would never get to use it.
    3. Income is missing in fewer training records than the training bar, and the number of prediction records where
       it is missing is at or above the prediction bar. The networks learn from the binary 1/0 column whether income
       is missing or not. Here they did not see income missing much, so they cannot learn not to rely on income when
       it is missing, and many prediction records need exactly that.
    4. Income is missing in no training record and in at least one prediction record. The networks never saw income
       missing, so they cannot learn what a missing income means.
Otherwise income is kept. Where it is missing, the cell gets the average and a binary 1/0 column is 1. Both networks
get that column, so they can learn not to rely on income when it is missing, and the sigma network can also give a
record without income a larger noise size. A kept predictor with missing values always has this column, and it is
missing in at least one training record.
The predictors themselves are not imputed. impute_column reports in .attrs["predictors"] what was done with every
predictor that has missing values, with the number of training records and of prediction records where it is observed
and where it is missing. When no predictor has a missing value none of this happens, and the run is the same as
without this step.

The two networks. The mean network is the outcome model of the paper. It predicts the outcome. The sigma network is
the sigma model of the paper. It is trained on the squared residuals of the mean network and predicts the noise size
of each record. With a bound, the output of the mean network is the bound plus a softplus, so every predicted mean is
above the bound. Without a bound its output is linear, so a predicted mean can be negative.

The weights. The self-normalized weights divide the predicted sigma of a prediction record by the root of the average
squared predicted sigma of the prediction records, so the squared weights of the prediction records average to one,
and the total noise variance of the plain draws is the variance of the residual pool. The observed-normalized weights
take that average over the records of the residual pool instead, the records whose residuals the draws take, with the
predicted sigma of the same sigma network,
    w = sigma / sqrt(mean(sigma_pool ** 2)).
The squared weight of a prediction record is then its predicted squared residual divided by the average predicted
squared residual of the pool records, so it says how many times the variance of the pool the record gets. The squared
weights of the prediction records average to the ratio of the two averages, not to one, and the weight of a record
does not depend on the other prediction records. The imputations carry in .attrs mean_squared_weight, the mean over
the fits of the average squared weight of the prediction records, before any weight is lowered.

The draws. Without a bound, a draw is the predicted mean of the record plus its weight times a residual drawn from the
centered residual pool (the plain draw). With a bound, the bounded draw step keeps every draw at or above the bound
while each record keeps its mean and its noise variance. For each record the lowest residuals are dropped from the
pool until no draw can fall below the bound, and the kept residuals are shifted and stretched back to mean zero and to
the SD of the full pool. At most half the pool is dropped, and the kept residuals must not all be equal. If all the
residuals of the pool are equal, every draw is the predicted mean.

The check of the bounded draw step. A record whose weight is too large for the pool to keep its draws above the bound
gets the largest weight the pool can carry for it, and the other weights are scaled up so that the squared sum of the
weights does not change. The check fails when even the largest weights of all the records together cannot carry that
sum, sum(max_weight**2) < sum(weights**2). This happens only with very few prediction records whose predicted means
are close to the bound. Every prediction record of a fit whose check fails takes a nearby draw. With a bound, the
imputations carry in .attrs the counts of the bounded draw step (listed in _counts), fits_check_failed among them.

Nearby draws. The records of the residual pool of a fit are training records (with bootstrap refits, the training
records that the bootstrap sample left out). For a prediction record, they are put in order of how close their
predicted means are to its predicted mean, on both sides. The record uses the k nearest, k = n^(2/3) for a pool of n
records (the rate the kNNSampler paper gives for neighbours matched on one number), and k_min when n^(2/3) is
smaller, never more than n. One of the k is drawn at random. The draw is the predicted mean of the record times the
outcome of that neighbour divided by the predicted mean of that neighbour, each measured from the bound,
    lower_bound + (mu - lower_bound) * (y - lower_bound) / (pred - lower_bound).
Outcomes are at or above the bound and predicted means above it, so no draw goes below the bound and every record
gets a draw. The nearby draw of a record does not depend on the other records or on the weights.

Buckets of residuals. This is an option, off by default, and buckets=True turns it on. Without it, all the prediction
records of a fit draw from the same residual pool. With it, a prediction record draws only the residuals of pool
records whose predicted sigma is close to its own. The records of the pool are put in order of their predicted sigma
and divided into buckets of about equal size, and a prediction record takes the bucket whose range holds its own
predicted sigma. The residuals of each bucket are centered at zero and rescaled to the variance of the full pool, so a
residual has the same variance from any bucket as from the full pool, and only the shape of the residuals changes. The
weights are made as without buckets. With a bound, the bounded draw step uses the bucket of each record as its pool,
the weights of all the records are still adjusted together, and a nearby draw takes its neighbours from the bucket of
the record.
n_buckets is the number of buckets. When it is not given, the function sets it. It is then the size of the pool divided
by 200, rounded down, and at most 10, and every bucket has at least 200 residuals. A pool of 900 residuals gives 4
buckets and a pool of 6,000 gives 10. A pool of fewer than 400 cannot be divided, so nothing changes, and a warning
says so. With bootstrap refits the pool holds about 37% of the training records. A number given in n_buckets is used as
it is, without the 10 and the 200. Records with the same predicted sigma always share a bucket, so fewer buckets are
made when there are not enough different values. The imputations carry in .attrs mean_buckets, the average number of
buckets over the fits, and mean_bucket_size, the average number of residuals in a bucket.

Model uncertainty. The networks are fitted on the training records, so their predictions carry estimation error.
Imputations that all reuse one fit leave that error out, and Rubin's rules then understate the variance of the
estimates. Each of the reps imputations therefore comes from its own fit. model_draws chooses how the fits are made.

    "bootstrap"   The default. Each fit refits both networks on a bootstrap sample of the training records, starting
                  from the weights of the full-data fit and training for refit_epochs passes (a warm start). The
                  weights of the prediction records in that fit come from its sigma network. Its residual pool comes
                  from the training records that the bootstrap sample left out, because residuals on the records a
                  network was just trained on are too small. The warm start keeps the refits closer to the full-data
                  fit than independent refits would be, so the model term is somewhat understated.
    "last_layer"  One full-data fit, no refitting. The output layer of the mean network is a regression of the outcome
                  on the last hidden layer. Each fit draws the coefficients of that regression from a normal
                  approximation to their sampling distribution (heteroskedasticity-robust covariance) and keeps the
                  hidden layers, the sigma network and the residual pool of the full fit. This carries the uncertainty
                  of the output layer only, so it understates the model term.
    "none"        One full-data fit reused for every imputation.

The returned predicted mean is always that of the full-data fit.

Overflow in the refits. Adam keeps a running average v of each squared gradient entry, which Keras updates as
v += (g**2 - v) * (1 - beta_2). An entry g above 1.84e19 has a square beyond the largest float32 number, so v becomes
infinite, the next step subtracts infinity from infinity, and the weights become NaN. The sigma network is trained on
squared residuals, so on an outcome in the hundreds of thousands with predictors far out in the tails (UCI Credit, whose
predictors reach 77 standard deviations from their means) its gradient entries pass that limit. The full-data fit is
protected by early stopping, which goes back to its best weights. A refit has no such step, so the refits clip every
gradient entry at 1.84e19. An entry below the limit passes unchanged, so every step that did not overflow is exactly
the step it was before, and the full-data fit is not clipped at all. As a last safety net, a refit whose predictions are
still not all finite is trained again on a new bootstrap sample, drawn from a generator of its own so that every other
refit keeps its sample. The number of new samples drawn this way is returned in .attrs["refits_redrawn"].

Seeds. seed fixes the networks, their training and the bootstrap samples. draw_seed fixes the random numbers of the
draws and is seed when it is not given. A benchmark that repeats the imputation over many train/test splits should give
each split its own draw_seed. The bounded draw step takes a residual by its position in the sorted pool, so with the
same random numbers in every split the same part of the pool (the largest residuals, say) is drawn in every split, and
the luck of the draws does not average out over the splits.
multi_sigma gives seed and draw_seed to impute_column as they are when one column is imputed. When several columns are
imputed, seed is the same for every column, and every column gets its own random numbers for the draws, made from
draw_seed and the name of the column. Two columns then never share those numbers, and the order of the list does not
matter.
"""
import warnings
import zlib

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

NORMALIZATIONS = ("self", "observed")
MODEL_DRAWS = ("bootstrap", "last_layer", "none")
K_MIN = 50                   # the smallest number of neighbours of the nearby draws
MIN_RECORDS = 100            # the 100 of the training bar and of the prediction bar, see the module docstring
MIN_DIFFERENT_VALUES = 10    # a continuous column has more different values than this
MAX_BUCKETS = 10             # the most buckets made when n_buckets is not given
MIN_BUCKET = 200             # the fewest residuals in a bucket when n_buckets is not given

_TINY = np.finfo(np.float32).tiny    # the smallest positive number float32 holds at full precision
_GRAD_LIMIT = float(np.sqrt(np.finfo(np.float32).max))    # 1.84e19, the largest gradient entry float32 can square
_MAX_REDRAWS = 20                    # new bootstrap samples tried for one refit whose training broke down
_MAX_DROP = 0.5                      # the bounded draw step drops at most this share of the residual pool for a record


# =====================================================================================================================
# The data
# =====================================================================================================================
def _prepare(base_df, target_df, y_col, x_cols, min_records=MIN_RECORDS):
    """
    The observed outcome and the standardized predictors of the training records, and the standardized predictors of
    the prediction records. Also returns what was done with every predictor that has missing values, with its counts
    (see Missing values in the predictors in the module docstring).
    """
    train = base_df[[y_col] + x_cols].dropna(subset=[y_col])    # the training records, where the outcome is observed
    y = train[y_col].to_numpy(float)
    X_train = train[x_cols].to_numpy(float)
    X_pred = target_df[x_cols].to_numpy(float)

    missing_train = np.isnan(X_train)
    missing_pred = np.isnan(X_pred)
    training_bar = min(min_records, 0.5 * len(X_train))
    prediction_bar = min(min_records, 0.5 * len(X_pred))
    keep = np.ones(len(x_cols), bool)     # the predictors that are used
    flag = np.zeros(len(x_cols), bool)    # the predictors that get a binary 1/0 column
    report = {}
    for j in np.flatnonzero(missing_train.any(axis=0) | missing_pred.any(axis=0)):
        counts = dict(training_observed=int((~missing_train[:, j]).sum()),
                      training_missing=int(missing_train[:, j].sum()),
                      prediction_observed=int((~missing_pred[:, j]).sum()),
                      prediction_missing=int(missing_pred[:, j].sum()))
        if counts["training_observed"] < training_bar:
            action = "dropped, too few observed values in the training data"
        elif counts["prediction_observed"] == 0:
            action = "dropped, missing from all of the prediction records"
        elif counts["training_missing"] < training_bar and counts["prediction_missing"] >= prediction_bar:
            action = "dropped, missing a lot in the prediction records and not in the training data"
        elif counts["training_missing"] == 0:
            action = "dropped, missing in the prediction records and never in the training data"
        else:
            action = "kept, average and 1/0 column"
        if action.startswith("dropped"):
            keep[j] = False
        else:
            flag[j] = True
        report[x_cols[j]] = dict(action=action, **counts)

    scaler = StandardScaler()
    if not report:
        # no predictor has a missing value
        X_train = scaler.fit_transform(X_train)
        X_pred = scaler.transform(X_pred)
        return y, X_train, X_pred, report

    if not keep.any():
        raise ValueError("Every predictor was dropped, so there is nothing to predict the outcome from.")
    # The scaler takes the average and the SD of the observed values of the training records and leaves the missing
    # values missing. A missing value then gets 0, which is the average after the standardization.
    X_train = scaler.fit_transform(X_train[:, keep])
    X_pred = scaler.transform(X_pred[:, keep])
    X_train[np.isnan(X_train)] = 0.0
    X_pred[np.isnan(X_pred)] = 0.0
    # the binary 1/0 columns, 1 where the value was missing
    X_train = np.column_stack([X_train, missing_train[:, flag].astype(float)])
    X_pred = np.column_stack([X_pred, missing_pred[:, flag].astype(float)])
    return y, X_train, X_pred, report


def _above(mu, bound):
    """
    Predicted means strictly above the bound. A softplus output can round to exactly zero in float32, so a mean that
    sits on the bound is moved to the smallest value above it.
    """
    lowest = bound + _TINY if bound == 0 else np.nextafter(bound, np.inf)
    return np.maximum(np.asarray(mu, dtype=np.float64), lowest)


# =====================================================================================================================
# The networks, their fit and their warm started refits
# =====================================================================================================================
def _network(n_inputs, output_activation=None):
    """The network of the mean model and of the sigma model, with three hidden layers of 128, 64 and 32 units."""
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_inputs,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation=output_activation),
    ])


def _fit(model, X, target, epochs, batch_size, patience, seed):
    """
    Keras fit with validation_split=0.1 and EarlyStopping(patience, restore_best_weights=True), step for step. The
    first 90% of the rows train, in batches taken in the order Keras fit uses after
    tf.keras.utils.set_random_seed(seed). After every pass the loss on the last 10% is computed batch by batch and
    averaged as Keras does. Training stops when that loss has not improved for patience passes, and the network gets
    the weights of its best pass. The steps run through Keras's own training and test functions, without the per-pass
    work of fit (data iterators, callbacks), which took most of the time on networks this small.
    """
    model.compile(optimizer="adam", loss="mse")
    X = np.asarray(X, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    n_train = int(np.floor(len(X) * (1.0 - 0.1)))
    order = _row_order(seed, n_train)
    X_val = X[n_train:]
    target_val = target[n_train:]
    best_loss = None
    best_weights = None
    wait = 0
    for epoch in range(epochs):
        for start in range(0, n_train, batch_size):
            rows = order[start:start + batch_size]
            model.train_on_batch(X[rows], target[rows])
        # The validation loss as Keras evaluate computes it, in float32. The batch losses are averaged with the batch
        # sizes as weights.
        total = np.float32(0)
        count = np.float32(0)
        for start in range(0, len(X_val), batch_size):
            stop = start + batch_size
            loss = np.float32(model.test_on_batch(X_val[start:stop], target_val[start:stop]))
            size = np.float32(len(X_val[start:stop]))
            total = np.float32(total + np.float32(loss * size))
            count = np.float32(count + size)
        val_loss = float(np.float32(total / count))
        wait += 1
        if best_loss is None or val_loss < best_loss:
            best_loss = val_loss
            best_weights = model.get_weights()
            wait = 0
        elif wait >= patience and epoch > 0:
            break
    model.set_weights(best_weights)


_ROW_ORDERS = {}    # the row orders already worked out, by seed and number of rows


def _row_order(seed, n):
    """
    The order in which Keras fit goes through n rows once tf.keras.utils.set_random_seed(seed) has been called. Keras
    fit with shuffle=True shuffles the rows once and feeds that same order in every pass. The shuffle below is the one
    Keras runs.
    """
    if (seed, n) not in _ROW_ORDERS:
        @tf.autograph.experimental.do_not_convert
        def shuffle(_):
            return tf.random.shuffle(tf.range(n, dtype=tf.int64))

        tf.random.set_seed(seed)
        _ROW_ORDERS[(seed, n)] = next(iter(tf.data.Dataset.range(1).map(shuffle))).numpy()
    return _ROW_ORDERS[(seed, n)]


def _fresh_adam(model):
    """The values of the variables of a new Adam optimizer for this model, as compile would create it."""
    optimizer = tf.keras.optimizers.Adam()
    optimizer.build(model.trainable_variables)
    return [v.numpy() for v in optimizer.variables]


def _refit(model, start_weights, fresh_adam, X, target, epochs, batch_size, order):
    """
    Warm start. Put the full-data weights back, start Adam again and train for a few passes on a bootstrap sample, so
    the network moves from the full-data fit toward the fit of the sample instead of being trained from scratch.

    This does what compiling the model again and calling fit would do, step for step. Adam goes back to the state of
    a new optimizer, and the batches are taken in the order Keras fit uses after tf.keras.utils.set_random_seed
    (order). The steps run through the training function Keras built for the full-data fit, so they are the same
    computation, without compiling and building that function again for every refit, which took most of the time.
    """
    model.set_weights(start_weights)
    for variable, value in zip(model.optimizer.variables, fresh_adam):
        variable.assign(value)
    X = np.asarray(X, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    for _ in range(epochs):
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            model.train_on_batch(X[rows], target[rows])


def _predict(model, X, offset=0.0):
    """The output of a network for the rows X, plus the offset."""
    return model.predict(X, verbose=0).reshape(-1) + offset


def _hidden(model, X):
    """Output of the last hidden layer of a network for the rows X."""
    h = tf.convert_to_tensor(np.asarray(X, dtype=np.float32))
    for layer in model.layers[:-1]:
        h = layer(h)
    return np.asarray(h.numpy(), dtype=np.float64)


def _fit_full(X_train, X_pred, y, seed, mean_epochs, sigma_epochs, batch_size, patience, bounded, bound):
    """
    The full-data fit, on all the training records. The mean network is trained on the outcome, and the sigma network
    on the squared residuals of the mean network. With a bound, the mean network has a softplus output and is trained
    on the outcome minus the bound, and the bound is added back to its output (the offset), so every predicted mean
    is above the bound. Without a bound its output is linear and the offset is zero.

    Returns the two networks, the offset, the residuals of the training records and the predicted means of the
    prediction records.
    """
    if bounded:
        activation, offset = "softplus", bound
    else:
        activation, offset = None, 0.0

    tf.keras.utils.set_random_seed(seed)
    mean_model = _network(X_train.shape[1], activation)
    _fit(mean_model, X_train, y - offset, mean_epochs, batch_size, patience, seed)
    resid = y - _predict(mean_model, X_train, offset)

    tf.keras.utils.set_random_seed(seed)
    sigma_model = _network(X_train.shape[1], "softplus")
    _fit(sigma_model, X_train, resid ** 2, sigma_epochs, batch_size, patience, seed)

    mu_pred = _predict(mean_model, X_pred, offset)
    return mean_model, sigma_model, offset, resid, mu_pred


# =====================================================================================================================
# The weights
# =====================================================================================================================
def _sigma(sigma_model, X):
    """Predicted sigma of the rows X, the root of the predicted squared residual, which is floored at 1e-8."""
    return np.sqrt(np.maximum(_predict(sigma_model, X), 1e-8))


def _self_normalized(sigma_pred):
    """
    Self-normalized weights. Prediction records with a larger predicted sigma get more noise and those with a smaller
    one get less, and mean(weights**2) = 1 over the prediction records keeps the total noise variance equal to the
    variance of the residual pool.
    """
    # The division by the mean changes the result only in its last digits. It stays because the runs of the paper
    # were made with it.
    weights = sigma_pred / np.mean(sigma_pred)
    return weights / np.sqrt(np.mean(weights ** 2))


def _observed_normalized(sigma_pred, sigma_pool):
    """
    Observed-normalized weights. The predicted sigma of every prediction record divided by the root of the average
    squared predicted sigma of the records of the residual pool, both from the same sigma network.
    """
    sigma_pred = np.asarray(sigma_pred, dtype=np.float64)
    sigma_pool = np.asarray(sigma_pool, dtype=np.float64)
    return sigma_pred / np.sqrt(np.mean(sigma_pool ** 2))


# =====================================================================================================================
# The fits, one for every imputation or one for all of them (see Model uncertainty in the module docstring)
#
# Each of the three functions below gives its fits one at a time. A fit is a dict with
#     mu            the predicted means of the prediction records
#     sigma         the predicted sigma of the prediction records
#     pool          the centered residual pool
#     sigma_pool    the predicted sigma of the records of the pool
#     mu_pool       the predicted means of the records of the pool
#     y_pool        the outcomes of the records of the pool
#     redraws       the number of new bootstrap samples drawn because the training of the refit broke down
# =====================================================================================================================
def _one_fit(full, X_train, X_pred, y):
    """model_draws="none". The full-data fit, with its residuals on all the training records as the pool."""
    mean_model, sigma_model, offset, resid, mu_pred = full
    yield dict(mu=mu_pred, sigma=_sigma(sigma_model, X_pred), pool=resid - resid.mean(),
               sigma_pool=_sigma(sigma_model, X_train), mu_pool=_predict(mean_model, X_train, offset), y_pool=y,
               redraws=0)


def _bootstrap_fits(full, X_train, X_pred, y, seed, batch_size, n_fits, refit_epochs, rng_model):
    """
    model_draws="bootstrap". Every fit refits both networks on a bootstrap sample of the training records, starting
    from the weights of the full-data fit. Its residual pool comes from the training records that the sample left
    out. The residuals of the records in the sample are too small, because the refit has just been trained on them,
    and a pool built from them shrinks the draws.
    """
    mean_model, sigma_model, offset = full[:3]
    mean_start = mean_model.get_weights()
    sigma_start = sigma_model.get_weights()
    mean_adam = _fresh_adam(mean_model)
    sigma_adam = _fresh_adam(sigma_model)
    # The refits clip every gradient entry at _GRAD_LIMIT (see Overflow in the refits in the module docstring). An
    # entry below the limit passes unchanged, so a step without an overflow is exactly the step it was before.
    for model in (mean_model, sigma_model):
        model.optimizer.clipvalue = _GRAD_LIMIT
        model.make_train_function(force=True)

    n = len(y)
    for t in range(n_fits):
        sample = rng_model.choice(n, size=n, replace=True)
        order = _row_order(seed + 1 + t, n)    # the batch order of Keras fit after set_random_seed(seed + 1 + t)
        redraws = 0
        while True:
            _refit(mean_model, mean_start, mean_adam, X_train[sample], y[sample] - offset, refit_epochs, batch_size,
                   order)
            resid = y[sample] - _predict(mean_model, X_train[sample], offset)
            _refit(sigma_model, sigma_start, sigma_adam, X_train[sample], resid ** 2, refit_epochs, batch_size, order)
            left_out = np.setdiff1d(np.arange(n), sample)    # about 37% of the training records
            pool_rows = left_out if len(left_out) > 1 else sample
            mu_pool = _predict(mean_model, X_train[pool_rows], offset)
            pool = y[pool_rows] - mu_pool
            mu = _predict(mean_model, X_pred, offset)
            sigma = _sigma(sigma_model, X_pred)
            if np.isfinite(mu).all() and np.isfinite(pool).all() and np.isfinite(_self_normalized(sigma)).all():
                break
            # The training of this refit broke down. Train it again on a new bootstrap sample, drawn from a generator
            # of its own so that every other refit keeps its sample.
            redraws += 1
            if redraws > _MAX_REDRAWS:
                raise ValueError(
                    f"The training of refit {t} broke down on {_MAX_REDRAWS + 1} bootstrap samples in a row.")
            sample = np.random.default_rng([seed, 1, t, redraws]).choice(n, size=n, replace=True)
        yield dict(mu=mu, sigma=sigma, pool=pool - pool.mean(), sigma_pool=_sigma(sigma_model, X_train[pool_rows]),
                   mu_pool=mu_pool, y_pool=y[pool_rows], redraws=redraws)


def _last_layer_fits(full, X_train, X_pred, y, bounded, n_fits, rng_model):
    """
    model_draws="last_layer". The output layer of the mean network is a regression of the outcome on the last hidden
    layer, with an intercept. Around the trained coefficients beta, a first-order expansion gives the sampling
    covariance (J'J)^-1 J' diag(e^2) J (J'J)^-1, where J is the design matrix of hidden features scaled by the slope
    of the output activation and e are the residuals of the training records. Every fit is a draw of beta from a
    normal with that covariance. The hidden layers, the sigma network and the residual pool stay those of the
    full-data fit.
    """
    mean_model, sigma_model, offset, resid, _ = full
    H = np.column_stack([_hidden(mean_model, X_train), np.ones(len(y))])
    H_pred = np.column_stack([_hidden(mean_model, X_pred), np.ones(len(X_pred))])
    W, b = mean_model.layers[-1].get_weights()
    beta = np.concatenate([W[:, 0], b]).astype(np.float64)
    if bounded:
        slope = 1.0 / (1.0 + np.exp(-(H @ beta)))    # the slope of the softplus output
    else:
        slope = np.ones(len(y))
    J = slope[:, None] * H
    A_inv = np.linalg.pinv(J.T @ J)
    V = A_inv @ (J.T @ (resid[:, None] ** 2 * J)) @ A_inv
    V = (V + V.T) / 2
    betas = rng_model.multivariate_normal(beta, V, size=n_fits)

    pool = resid - resid.mean()
    sigma = _sigma(sigma_model, X_pred)
    sigma_pool = _sigma(sigma_model, X_train)
    mu_pool = _predict(mean_model, X_train, offset)
    for drawn_beta in betas:
        output = H_pred @ drawn_beta
        if bounded:
            output = np.logaddexp(0.0, output)    # the softplus
        yield dict(mu=output + offset, sigma=sigma, pool=pool, sigma_pool=sigma_pool, mu_pool=mu_pool, y_pool=y,
                   redraws=0)


# =====================================================================================================================
# The buckets of residuals (see Buckets of residuals in the module docstring)
#
# The draw steps below get the buckets of a fit as a list with one pair for every bucket, the rows of its records in the
# pool and the rows of its prediction records. Without buckets the list has one pair, which holds all of them.
# =====================================================================================================================
def _cutoffs(places, n_pool, n_buckets, smallest):
    """
    The cutoffs that divide the sorted pool into n_buckets buckets, as positions in the sorted order. places are the
    positions between two different predicted sigmas. A cutoff falls only on one of them, so equal sigmas stay together,
    and every bucket gets at least smallest residuals. Among the cutoffs that allow this, the ones closest to buckets of
    equal size are taken (the smallest sum of the distances). Returns None when no cutoffs allow it.

    The cutoffs are placed one after the other. For every place the current cutoff can take, cost holds the smallest
    sum of distances so far, and before remembers where the cutoff before it is in that sum.
    """
    places = places[(places >= smallest) & (places <= n_pool - smallest)]
    if len(places) == 0:
        return None
    equal = np.arange(1, n_buckets) * n_pool / n_buckets    # the cutoffs of buckets of equal size
    # for every place, the last place that leaves smallest residuals between the two, -1 when there is none
    last = np.searchsorted(places, places - smallest, side="right") - 1
    cost = np.abs(places - equal[0])
    before = []
    for cutoff in equal[1:]:
        lowest = np.minimum.accumulate(cost)    # the lowest cost up to every place, and the place that has it
        lowest_at = np.maximum.accumulate(np.where(cost == lowest, np.arange(len(places)), 0))
        cost = np.where(last >= 0, np.abs(places - cutoff) + lowest[last], np.inf)
        before.append(lowest_at[last])
    chosen = [np.argmin(cost)]    # the last cutoff, and from it back to the first
    if cost[chosen[0]] == np.inf:
        return None
    for step in reversed(before):
        chosen.append(step[chosen[-1]])
    return places[chosen[::-1]]


def _buckets(sigma_pool, sigma_pred, n_buckets=None):
    """
    The buckets of one fit, as the list of pairs described above, made from the predicted sigma of the records of the
    pool and of the prediction records. The border between two buckets is halfway between the largest sigma of the lower
    one and the smallest sigma of the upper one.
    """
    sigma_pool = np.asarray(sigma_pool, dtype=np.float64)
    n_pool = len(sigma_pool)
    if n_buckets is None:
        n_buckets = min(MAX_BUCKETS, n_pool // MIN_BUCKET)
        smallest = MIN_BUCKET
    else:
        n_buckets = min(n_buckets, n_pool // 2)
        smallest = 2    # a residual alone in its bucket has no spread

    in_order = np.sort(sigma_pool)
    places = np.flatnonzero(in_order[1:] > in_order[:-1]) + 1
    cutoffs = None
    while cutoffs is None and n_buckets > 1:
        cutoffs = _cutoffs(places, n_pool, n_buckets, smallest)
        n_buckets -= 1    # when this number is not possible, one bucket less is tried
    if cutoffs is None:
        borders = []    # one bucket
    else:
        borders = (in_order[cutoffs - 1] + in_order[cutoffs]) / 2
    pool_bucket = np.searchsorted(borders, sigma_pool, side="right")
    pred_bucket = np.searchsorted(borders, sigma_pred, side="right")
    return [(np.flatnonzero(pool_bucket == b), np.flatnonzero(pred_bucket == b)) for b in range(len(borders) + 1)]


def _bucket_pools(pool, buckets):
    """
    The residuals each bucket draws from. One bucket draws from the pool as it is. With more, the residuals of each
    bucket are centered at zero and rescaled to the SD of the full pool. Residuals that are all equal cannot be
    rescaled and become zero.
    """
    if len(buckets) == 1:
        return [pool]
    pools = []
    for pool_rows, _ in buckets:
        residuals = pool[pool_rows] - pool[pool_rows].mean()
        if residuals.std() > 0.0:
            residuals = residuals * (pool.std() / residuals.std())
        pools.append(residuals)
    return pools


# =====================================================================================================================
# The plain draw
# =====================================================================================================================
def _plain_draws(mu, weights, pool, buckets, reps, rng):
    """
    The plain draw. Each draw is the predicted mean plus the weight times a residual drawn from the centered pool, or
    from the bucket of the record.
    """
    pools = _bucket_pools(pool, buckets)
    draws = np.empty((len(mu), reps), float)
    for r in range(reps):
        for (_, rows), residuals in zip(buckets, pools):
            draws[rows, r] = mu[rows] + rng.choice(residuals, size=len(rows), replace=True) * weights[rows]
    return draws


# =====================================================================================================================
# The bounded draw step
# =====================================================================================================================
def _cut_pool(pool):
    """
    The part of the bounded draw step that depends only on the residual pool. Cut k drops the k lowest residuals.
    Returns a dict with the sorted centered pool, its size and its SD, and for every valid cut the number of residuals
    it drops (valid), the mean and the SD of the residuals it keeps, and the lowest kept residual after the shift and
    the stretch. For a pool whose residuals are all equal the dict has only the pool, its size and its SD of zero.
    """
    # The pool arrives centered. Centering it again changes it only in its last digits, and it stays because the runs
    # of the paper were made with it.
    pool = np.sort(pool - pool.mean())    # lowest first
    n_pool = len(pool)
    pool_sd = pool.std()
    cuts = {"pool": pool, "n_pool": n_pool, "pool_sd": pool_sd}
    if pool_sd == 0.0:
        return cuts

    # Mean and population variance of the residuals kept by cut k (the pool without its k lowest values), for every k,
    # accumulated from the top of the pool with Welford's recurrence so that no large sums are subtracted from each
    # other.
    kept_mean = np.empty(n_pool)
    kept_var = np.empty(n_pool)
    mean, sum_squares, count = 0.0, 0.0, 0
    for k in range(n_pool - 1, -1, -1):
        x = pool[k]
        count += 1
        delta = x - mean
        mean += delta / count
        sum_squares += delta * (x - mean)
        kept_mean[k] = mean
        kept_var[k] = sum_squares / count

    # A cut drops at most _MAX_DROP of the pool. A cut whose kept residuals are all equal has zero variance and cannot
    # be stretched, so it is not valid.
    n_cuts = int(_MAX_DROP * n_pool) + 1
    usable = (pool[:n_cuts] < pool[-1]) & (kept_var[:n_cuts] > 0.0)
    valid = np.arange(n_cuts)[usable]
    cuts["valid"] = valid
    cuts["kept_mean"] = kept_mean[valid]
    cuts["kept_sd"] = np.sqrt(kept_var[valid])
    cuts["lowest_kept"] = (pool[valid] - cuts["kept_mean"]) * pool_sd / cuts["kept_sd"]
    cuts["top"] = np.maximum.accumulate(cuts["lowest_kept"])
    return cuts


def _max_weights(cuts, mu, bound):
    """The largest weight the pool can carry for each record with predicted mean mu."""
    room = mu - bound    # the distance from the predicted mean down to the bound
    # The largest weight that keeps the lowest draw of a record at the bound, taken a hair smaller so that rounding
    # cannot put a draw below the bound
    return room / -cuts["lowest_kept"].max() * (1 - 1e-12)


def _cut_weights(max_weight, weights):
    """
    The weights of the bounded draw step for one fit. A record whose weight is above the largest weight the pool can
    carry for it (max_weight) gets that largest weight, and the other weights are scaled up so that the squared sum of
    the weights does not change. The check fails when even the largest weights of all the records together cannot carry
    that sum. The weights are then not used, because every record takes a nearby draw.

    Returns the weights, the records whose weight was lowered, and whether the check failed.
    """
    n = len(weights)
    target = np.sum(weights ** 2)
    capacity = np.sum(max_weight ** 2)
    if capacity < target * (1 - 1e-9):    # the check, with a margin for rounding
        return weights, np.zeros(n, bool), True

    original = weights
    lowered = np.zeros(n, bool)
    while ((weights > max_weight) & ~lowered).any():
        lowered |= weights > max_weight
        if lowered.all():
            weights = max_weight.copy()    # every weight at its limit, the limits carry the target together
            break
        scale = np.sqrt((target - np.sum(max_weight[lowered] ** 2)) / np.sum(original[~lowered] ** 2))
        weights = np.where(lowered, max_weight, original * scale)
    return weights, lowered, False


def _cut_draws(cuts, mu, weights, u, bound):
    """
    One draw of the bounded draw step for every record, with its uniform numbers u given. Each record takes the
    smallest valid cut that keeps its lowest draw at or above the bound. The kept residuals are shifted and stretched
    back to mean zero and to the SD of the full pool. Returns the draws and the share of the pool each record drops.
    """
    room = mu - bound
    position = np.searchsorted(cuts["top"], -room / weights)
    cut = cuts["valid"][position]    # the number of residuals dropped
    shift = cuts["kept_mean"][position]
    stretch = cuts["pool_sd"] / cuts["kept_sd"][position]
    donor = cut + np.floor(u * (cuts["n_pool"] - cut)).astype(int)
    return mu + weights * (cuts["pool"][donor] - shift) * stretch, cut / cuts["n_pool"]


def _near_k(n_pool, k_min=K_MIN):
    """Number of neighbours of the nearby draws, n^(2/3) of the pool and at least k_min, never more than the pool."""
    k = max(np.ceil(n_pool ** (2 / 3)), k_min)
    return int(min(n_pool, k))


def _nearby_draws(mu, y_pool, mu_pool, u, bound, k, chunk=256):
    """
    Nearby draws (see the module docstring) for the records with predicted means mu and uniform numbers u. y_pool and
    mu_pool are the outcomes and the predicted means of the records of the pool, in the same order. A predicted mean
    of a pool record that sits on the bound is moved just above it (_above), so the division is always defined. Each
    record draws one of its k nearest pool records, the one at place floor(u * k) counted from the nearest. The
    records are handled chunk at a time to limit the memory. Returns the draws.
    """
    mu_pool = _above(mu_pool, bound)
    draws = np.empty(len(mu))
    for start in range(0, len(mu), chunk):
        stop = min(start + chunk, len(mu))
        distance = np.abs(mu_pool[None, :] - mu[start:stop, None])
        nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
        place = np.floor(u[start:stop] * k).astype(int)
        j = nearest[np.arange(stop - start), place]    # the drawn neighbour of each record
        draws[start:stop] = bound + (mu[start:stop] - bound) * (y_pool[j] - bound) / (mu_pool[j] - bound)
    return draws


def _bounded_draws(mu, weights, pool, mu_pool, y_pool, buckets, reps, rng, bound, k_min=K_MIN):
    """
    The draw step of bounded Multi Sigma for one fit. For each record the lowest residuals are dropped from the pool
    until no draw can fall below the bound, and the kept residuals are shifted and stretched back to mean zero and to
    the SD of the full pool, so the record keeps its mean mu and the noise variance weights**2 * var(pool) of the
    plain draw. A record that sits too close to the bound for any valid cut to carry its weight gets the largest
    weight the pool can carry for it, and the other weights are scaled up so that sum(weights**2) does not change.
    When the check fails (see the module docstring) every record takes a nearby draw, with the same uniform numbers.
    mu is above the bound (_above). pool is the centered residual pool, and mu_pool and y_pool the predicted means
    and the outcomes of its records, in the same order. They are used only by the nearby draws. With buckets, each
    record has the bucket it is in as its pool, and the weights of all the records are adjusted together.

    Returns a dict with the draws, the share of the pool dropped for each record, the records whose weight was
    lowered, and whether the check failed.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if not (np.isfinite(mu).all() and np.isfinite(weights).all() and np.isfinite(pool).all()):
        raise ValueError("The predicted means, the weights and the residual pool must all be finite.")

    n = len(mu)
    cuts = [_cut_pool(residuals) for residuals in _bucket_pools(pool, buckets)]
    max_weight = np.full(n, np.inf)
    for (_, rows), cut in zip(buckets, cuts):
        if cut["pool_sd"] > 0.0:
            max_weight[rows] = _max_weights(cut, mu[rows], bound)
    weights, lowered, failed = _cut_weights(max_weight, weights)

    draws = np.empty((n, reps))
    share = np.zeros(n)
    for r in range(reps):
        u = rng.random(n)
        for (pool_rows, rows), cut in zip(buckets, cuts):
            if cut["pool_sd"] == 0.0:
                # residuals that are all equal carry no noise, so every draw is the predicted mean
                draws[rows, r] = mu[rows]
            elif failed:
                k = _near_k(len(pool_rows), k_min)
                draws[rows, r] = _nearby_draws(mu[rows], y_pool[pool_rows], mu_pool[pool_rows], u[rows], bound, k)
            else:
                draws[rows, r], share[rows] = _cut_draws(cut, mu[rows], weights[rows], u[rows], bound)
    return dict(draws=draws, share=share, lowered=lowered, failed=failed)


def _counts(steps):
    """
    The counts of the bounded draw step over the fits, for .attrs of the imputations.

    fits_check_failed               fits whose check failed (with bootstrap refits, one fit per imputation)
    mean_share_of_pool_dropped      the share of the pool (or of its bucket) each record drops, averaged over the
                                    records and over the fits whose check passed
    rows_with_lowered_weight        the average number of records whose weight was lowered, over the fits whose check
                                    passed
    values_drawn_nearby             values drawn nearby, records times imputations
    values_not_imputed              of those, values that are missing or not finite
    """
    passed = [step for step in steps if not step["failed"]]
    failed = [step for step in steps if step["failed"]]
    if passed:
        share_dropped = float(np.mean([step["share"].mean() for step in passed]))
        rows_lowered = float(np.mean([step["lowered"].sum() for step in passed]))
    else:
        share_dropped = float("nan")
        rows_lowered = float("nan")
    return {"fits_check_failed": len(failed),
            "mean_share_of_pool_dropped": share_dropped,
            "rows_with_lowered_weight": rows_lowered,
            "values_drawn_nearby": int(sum(step["draws"].size for step in failed)),
            "values_not_imputed": int(sum((~np.isfinite(step["draws"])).sum() for step in failed))}


# =====================================================================================================================
# Multi Sigma for one column
# =====================================================================================================================
def impute_column(
    base_df,
    target_df,
    y_col,
    x_cols,
    bounded=True,
    lower_bound=0.0,
    normalization="self",
    reps=20,
    seed=0,
    mean_epochs=1000,
    sigma_epochs=1000,
    batch_size=256,
    patience=20,
    model_draws="bootstrap",
    refit_epochs=5,
    draw_seed=None,
    k_min=K_MIN,
    min_records=MIN_RECORDS,
    buckets=False,
    n_buckets=None,
):
    """
    Multi Sigma imputation of one column. The outcome y_col is imputed for the prediction records (the rows of
    target_df) from the training records (the rows of base_df where y_col is observed) and the predictors x_cols.
    multi_sigma calls this once for every column to impute.

    bounded, lower_bound and normalization choose the method (see the module docstring). The default is MS-SN with
    the bound at zero.

    reps is the number of imputations. Each comes from its own fit, made as model_draws says, with refit_epochs
    passes for a bootstrap refit. mean_epochs, sigma_epochs, batch_size and patience are the training settings of the
    two networks on the training records. seed fixes the networks and the bootstrap samples, and draw_seed the random
    numbers of the draws (seed when it is not given). k_min is the smallest number of neighbours of the nearby draws.

    The predictors may have missing values, in the training records and in the prediction records (see Missing
    values in the predictors in the module docstring). min_records is the 100 of the training bar and of the
    prediction bar described there.

    buckets=True draws the residual of each record from the bucket that matches its predicted sigma (see Buckets of
    residuals in the module docstring). n_buckets is the number of buckets. When it is not given, the function sets it.

    Returns the imputations of the prediction records, one column per imputation, and their predicted means from the
    full-data fit. The imputations carry in .attrs the number of new bootstrap samples drawn because the training of
    a refit broke down (refits_redrawn) and mean_squared_weight, with a bound the counts of _counts, with buckets
    their average number over the fits (mean_buckets) and the average number of residuals in a bucket
    (mean_bucket_size), and, when a predictor has missing values, what was done with each such predictor (predictors).
    """
    # A wrong name here would otherwise run another method without any error
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}.")
    if model_draws not in MODEL_DRAWS:
        raise ValueError(f"model_draws must be one of {MODEL_DRAWS}.")
    if n_buckets is not None and not buckets:
        raise ValueError("n_buckets is used only when buckets is True.")

    y, X_train, X_pred, predictors = _prepare(base_df, target_df, y_col, x_cols, min_records)
    dropped = []
    for name, what in predictors.items():
        if what["action"].startswith("dropped"):
            reason = what["action"][len("dropped, "):]
            dropped.append(f"{name} ({reason}, missing in {what['training_missing']} of {len(X_train)} training "
                           f"records and in {what['prediction_missing']} of {len(X_pred)} prediction records)")
    if dropped:
        warnings.warn(f"Predictors dropped in the imputation of {y_col}, each with its reason and the number of "
                      "records where it is missing. " + ", ".join(dropped) + ".")
    bound = float(lower_bound)
    if bounded and (y < bound).any():
        raise ValueError(
            f"{int((y < bound).sum())} observed values of {y_col} are below the lower bound {bound:g}. Set lower_bound "
            f"to the lowest value {y_col} can take, or set bounded=False if it has no lower bound. In multi_sigma, "
            "bounded and lower_bound can be a dictionary with a value for each column.")

    full = _fit_full(X_train, X_pred, y, seed, mean_epochs, sigma_epochs, batch_size, patience, bounded, bound)
    rng_model = np.random.default_rng([seed, 1])    # for the bootstrap samples or the coefficient draws
    rng = np.random.default_rng(seed if draw_seed is None else draw_seed)    # for the draws
    if model_draws == "bootstrap":
        fits = _bootstrap_fits(full, X_train, X_pred, y, seed, batch_size, reps, refit_epochs, rng_model)
    elif model_draws == "last_layer":
        fits = _last_layer_fits(full, X_train, X_pred, y, bounded, reps, rng_model)
    else:
        fits = _one_fit(full, X_train, X_pred, y)
    per_fit = reps if model_draws == "none" else 1    # "none" has one fit for all the imputations, the others one each

    blocks = []             # the draws of every fit
    steps = []              # what the bounded draw step gives back for every fit
    squared_weights = []    # the average squared weight of every fit
    bucket_counts = []      # the number of buckets of every fit, when there are buckets
    bucket_sizes = []       # the average number of residuals in a bucket of every fit
    redraws = 0
    for fit in fits:
        if normalization == "self":
            weights = _self_normalized(fit["sigma"])
        else:
            weights = _observed_normalized(fit["sigma"], fit["sigma_pool"])
        if buckets:
            fit_buckets = _buckets(fit["sigma_pool"], fit["sigma"], n_buckets)
            bucket_counts.append(len(fit_buckets))
            bucket_sizes.append(len(fit["pool"]) / len(fit_buckets))
        else:
            fit_buckets = [(np.arange(len(fit["pool"])), np.arange(len(fit["mu"])))]    # all the records together
        if bounded:
            step = _bounded_draws(_above(fit["mu"], bound), weights, fit["pool"], fit["mu_pool"], fit["y_pool"],
                                  fit_buckets, per_fit, rng, bound, k_min)
            steps.append(step)
            blocks.append(step["draws"])
        else:
            blocks.append(_plain_draws(fit["mu"], weights, fit["pool"], fit_buckets, per_fit, rng))
        squared_weights.append(float(np.mean(np.asarray(weights, dtype=np.float64) ** 2)))
        redraws += fit["redraws"]

    draws = np.hstack(blocks)    # the imputations side by side, one column each
    imps = pd.DataFrame(draws, index=target_df.index, columns=[f"imp_{i + 1}" for i in range(draws.shape[1])])
    if bounded:
        imps.attrs.update(_counts(steps))
    imps.attrs["refits_redrawn"] = redraws
    imps.attrs["mean_squared_weight"] = float(np.mean(squared_weights))
    if buckets:
        imps.attrs["mean_buckets"] = float(np.mean(bucket_counts))
        imps.attrs["mean_bucket_size"] = float(np.mean(bucket_sizes))
        if n_buckets is None and max(bucket_counts) == 1:
            warnings.warn(f"The residual pool of {y_col} cannot be divided into buckets of at least {MIN_BUCKET} "
                          "residuals, so no buckets were used. To use buckets anyway, set their number in n_buckets.")
    if predictors:
        imps.attrs["predictors"] = predictors
    mu_full = full[4]    # the predicted means of the prediction records from the full-data fit
    return imps, mu_full


# =====================================================================================================================
# Multi Sigma, the function to call
# =====================================================================================================================
class Completed(list):
    """The completed data, one item per imputation. info holds, for every imputed column, what was reported for it."""
    info = None


def _columns_of_y(y):
    """
    The column or columns passed as y, as a data frame. A column without a name is called y, and the columns of an
    array are called y0, y1 and so on.
    """
    if isinstance(y, pd.DataFrame):
        return y
    if isinstance(y, pd.Series):
        return y.to_frame("y" if y.name is None else y.name)
    if y.ndim == 1:
        return pd.DataFrame({"y": y})
    return pd.DataFrame(y, columns=[f"y{k}" for k in range(y.shape[1])])


def _names(value):
    """A name or a list of names, as a list."""
    return list(value) if isinstance(value, (list, tuple, pd.Index)) else [value]


def _listed(names):
    return ", ".join(str(name) for name in names)


def _not_continuous(column):
    """Why a column is not continuous, or None when it is."""
    if not pd.api.types.is_numeric_dtype(column):
        return "it does not hold numbers"
    different = int(column.nunique())    # missing values are not counted
    if different <= MIN_DIFFERENT_VALUES:
        return f"it has only {different} different values"
    return None


def _of(setting, column, default):
    """The value of a setting for one column. A setting is one value for every column or a dictionary by column."""
    return setting.get(column, default) if isinstance(setting, dict) else setting


def multi_sigma(
    data,
    y,
    x=None,
    bounded=True,
    lower_bound=0.0,
    normalization="self",
    reps=20,
    seed=0,
    mean_epochs=1000,
    sigma_epochs=1000,
    batch_size=256,
    patience=20,
    model_draws="bootstrap",
    refit_epochs=5,
    draw_seed=None,
    k_min=K_MIN,
    min_records=MIN_RECORDS,
    buckets=False,
    n_buckets=None,
):
    """
    Multi Sigma imputation of the missing values of one or more continuous columns (see How to call it in the module
    docstring).

    data is a data frame or a NumPy array. y says what to impute. A name imputes that column of data, a list of names
    imputes each of them, and "all" imputes every continuous column of data that has missing values. y can also be
    the column itself (a pandas Series or a NumPy array) or several columns (a data frame or an array), and data then
    holds only the predictors. x lists the predictors. Without it, every other column of data is a predictor.

    bounded, lower_bound and normalization choose the method. bounded and lower_bound are one value for every column
    or a dictionary with a value for each column. The other settings are those of impute_column and are the same for
    every column. Among them, buckets=True draws the residual of each record from the bucket that matches its predicted
    sigma, and n_buckets sets the number of buckets (see Buckets of residuals in the module docstring).

    Returns a list with one item per imputation, each the data (or the y that was passed) with the missing values of
    the imputed columns filled. Its .info holds, for every imputed column, what impute_column reports, the number of
    records imputed (records_imputed) and their predicted means (predicted_mean).
    """
    table = data
    if isinstance(data, np.ndarray):
        table = pd.DataFrame(data)    # the columns are then named by their positions
    if not table.columns.is_unique:
        raise ValueError("The column names of the data must all be different.")
    y_is_data = isinstance(y, (pd.Series, pd.DataFrame, np.ndarray))
    impute_all = isinstance(y, str) and y == "all"
    if y_is_data:
        # y is the column itself, or several columns. The data hold only the predictors.
        Y = _columns_of_y(y)
        columns = list(Y.columns)
        shared = [c for c in columns if c in table.columns]
        if shared:
            raise ValueError(f"y and the data both have a column called {_listed(shared)}. When y is passed as data, "
                             "the data hold only the predictors.")
        work = table.copy()
        for c in columns:
            work[c] = Y[c].to_numpy()
    else:
        # y names the columns of the data to impute
        work = table
        if impute_all:
            columns = [c for c in table.columns if table[c].isna().any()]
            if not columns:
                raise ValueError("No column of the data has a missing value, so there is nothing to impute.")
        else:
            columns = _names(y)
        unknown = [c for c in columns if c not in table.columns]
        if unknown:
            raise ValueError(f"y names what is not a column of the data, {_listed(unknown)}. A column passed as data "
                             "must be a pandas object or a NumPy array.")

    # the predictors, before the column that is imputed is taken out of them
    candidates = list(table.columns) if x is None else _names(x)
    unknown = [c for c in candidates if c not in table.columns]
    if unknown:
        raise ValueError(f"x names what is not a column of the data, {_listed(unknown)}.")
    for name, setting in (("bounded", bounded), ("lower_bound", lower_bound)):
        if isinstance(setting, dict):
            extra = [c for c in setting if c not in columns]
            if extra:
                raise ValueError(f"{name} has a value for {_listed(extra)}, which is not imputed.")

    # A named column without a missing value is skipped. Every column that is imputed must be continuous.
    todo = [c for c in columns if work[c].isna().any()]
    for c in columns:
        if c not in todo:
            warnings.warn(f"The column {c} has no missing value, so nothing is imputed in it.")
    not_continuous = []
    for c in todo:
        why = _not_continuous(work[c])
        if why:
            not_continuous.append(f"{c} ({why})")
    if not_continuous:
        message = ("A column to impute must be continuous, which means that it holds numbers and has more than "
                   f"{MIN_DIFFERENT_VALUES} different values. Not continuous, {', '.join(not_continuous)}.")
        if impute_all:
            message += (' With y="all" every column that has missing values is imputed. To leave a column out, name '
                        'the columns to impute in y.')
        raise ValueError(message)
    text = [p for p in candidates if not pd.api.types.is_numeric_dtype(work[p])]
    if todo and text:
        raise ValueError(f"A predictor must hold numbers. These do not, {_listed(text)}. Turn each into 0/1 columns "
                         "first, or leave it out by listing the predictors in x.")
    if todo:
        # the columns that are used, each once, as numbers with decimals
        work = work[list(dict.fromkeys(todo + candidates))].astype("float64")

    settings = dict(normalization=normalization, reps=reps, seed=seed, mean_epochs=mean_epochs,
                    sigma_epochs=sigma_epochs, batch_size=batch_size, patience=patience, model_draws=model_draws,
                    refit_epochs=refit_epochs, k_min=k_min, min_records=min_records, buckets=buckets,
                    n_buckets=n_buckets)
    info = {}
    filled = {}
    for c in todo:
        missing = work[c].isna().to_numpy()    # the prediction records of this column
        predictors = [p for p in candidates if p != c]
        if len(columns) == 1:
            column_draw_seed = draw_seed
        else:
            # every column gets its own random numbers for the draws, made from draw_seed and the name of the column
            given = seed if draw_seed is None else draw_seed
            column_draw_seed = np.atleast_1d(given).tolist() + [zlib.crc32(str(c).encode("utf8"))]
        imps, mu = impute_column(work, work.loc[missing], c, predictors, bounded=_of(bounded, c, True),
                                 lower_bound=_of(lower_bound, c, 0.0), draw_seed=column_draw_seed, **settings)
        filled[c] = (np.flatnonzero(missing), imps.to_numpy())
        info[c] = dict(imps.attrs, records_imputed=int(missing.sum()),
                       predicted_mean=pd.Series(np.asarray(mu), index=work.index[missing], name=c))

    completed = Completed()
    for r in range(reps):
        done = (Y if y_is_data else table).copy()
        for c, (rows, values) in filled.items():
            column = work[c].to_numpy(copy=True)
            column[rows] = values[:, r]
            done[c] = column
        # each item comes back in the form in which the data were passed
        if isinstance(y, pd.Series):
            done = done.iloc[:, 0].rename(y.name)
        elif isinstance(y, np.ndarray):
            done = done.to_numpy()
            if y.ndim == 1:
                done = done[:, 0]
        elif not y_is_data and isinstance(data, np.ndarray):
            done = done.to_numpy()
        completed.append(done)
    completed.info = info
    return completed
