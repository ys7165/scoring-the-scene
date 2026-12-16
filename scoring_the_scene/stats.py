"""Film-level statistics: per-feature tests (OLS with HC3 standard errors) and the
joint logistic model with bootstrap intervals."""
import numpy as np
from scipy import stats


def ols_hc3(y, X):
    """Least squares with HC3 robust covariance. Returns coefficients, standard errors, df."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    w = (resid / (1 - h)) ** 2
    cov = XtX_inv @ (X.T * w) @ X @ XtX_inv
    return beta, np.sqrt(np.diag(cov)), n - k


def film_means(units, cols):
    """Unit values -> song means -> film means."""
    songs = units.groupby("song_id").agg(**{c: (c, "mean") for c in cols},
                                         film=("imdb_id", "first"), label=("label", "first"),
                                         era=("era", "first"))
    return songs.groupby("film").agg(**{c: (c, "mean") for c in cols},
                                     label=("label", "first"), era=("era", "first")).reset_index()


def class_effect(films, feat):
    """feature ~ class + era (OLS, HC3). Returns the era-adjusted class difference, its 95% CI,
    the two-sided p, and d = difference / SD of the feature across all films."""
    y = films[feat].values.astype(float)
    sd = y.std(ddof=1)
    eras = sorted(films["era"].unique())
    X = [np.ones(len(films)), films["label"].values.astype(float)]
    X += [(films["era"] == e).astype(float).values for e in eras[1:]]
    beta, se, df = ols_hc3(y, np.column_stack(X))
    t = beta[1] / se[1]
    p = 2 * stats.t.sf(abs(t), df)
    half = stats.t.ppf(0.975, df) * se[1]
    return {"diff": beta[1], "lo": beta[1] - half, "hi": beta[1] + half, "p": p,
            "d": beta[1] / sd, "d_lo": (beta[1] - half) / sd, "d_hi": (beta[1] + half) / sd}


def joint_weights(films, X, y, n_boot=2000, seed=0):
    """Logistic regression of class on all standardized features + era (C = 1e6, i.e.
    negligible regularization), with percentile-bootstrap intervals (films resampled
    within class)."""
    from sklearn.linear_model import LogisticRegression
    Z = (X - X.mean(0)) / X.std(0)
    eras = sorted(films["era"].unique())
    E = np.column_stack([(films["era"] == e).astype(float) for e in eras[1:]]) if len(eras) > 1 else np.empty((len(Z), 0))
    W = np.hstack([Z, E])
    m = lambda Xm, ym: LogisticRegression(C=1e6, max_iter=10000).fit(Xm, ym).coef_[0][:Z.shape[1]]
    b = m(W, y)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    bs = np.array([m(W[i], y[i]) for i in
                   (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot))])
    return b, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
