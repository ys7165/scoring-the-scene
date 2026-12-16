"""Logistic regression over clips or windows, scored at the film level, with repeated
5-fold cross-validation over films (stratified by genre x era)."""
import numpy as np
import pandas as pd


def bce(z, y):
    return np.logaddexp(0.0, z) - y * z


def fit(X, y, C=1.0):
    """standardize -> L2 logistic regression, classes weighted equally."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(X, y)


def to_films(units):
    """Unit logits -> song logits (mean) -> film logits (mean of songs)."""
    songs = units.groupby("song_id").agg(film=("imdb_id", "first"), label=("label", "first"),
                                         logit=("logit", "mean")).reset_index()
    songs["loss"] = bce(songs["logit"].values, songs["label"].values)
    films = songs.groupby("film").agg(label=("label", "first"), logit=("logit", "mean"),
                                      song_loss=("loss", "mean"), n_songs=("logit", "size")).reset_index()
    return songs, films


def metrics(songs, films):
    from sklearn.metrics import roc_auc_score
    return {"film_auc": roc_auc_score(films["label"], films["logit"]),
            "film_acc": float(((films["logit"] > 0) == films["label"]).mean()),
            "film_logloss": float(films["song_loss"].mean()),
            "song_auc": roc_auc_score(songs["label"], songs["logit"])}


def cv_folds(films, k, seed):
    """Film-level folds, stratified by genre x era."""
    from sklearn.model_selection import StratifiedGroupKFold
    strata = films["genre"] + "_" + films["era"].astype(str)
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [films["imdb_id"].values[te] for _, te in skf.split(films, strata, films["imdb_id"])]


def bootstrap_auc(film_tables, ref, n=2000, seed=0):
    """Resample films (within class) 2000 times and recompute every table's film AUC on
    the same resamples: 95% percentile interval of each AUC. `ref` names the table whose
    film order defines the resamples (any table gives the same films; kept for exact
    reproducibility of the original run)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    base = film_tables[ref].set_index("film")
    ids = {lab: base.index[base["label"] == lab].to_numpy() for lab in (0, 1)}
    tables = {k: v.set_index("film") for k, v in film_tables.items()}
    draws = {k: [] for k in tables}
    for _ in range(n):
        pick = np.concatenate([rng.choice(ids[0], len(ids[0])), rng.choice(ids[1], len(ids[1]))])
        for k, t in tables.items():
            s = t.loc[pick]
            draws[k].append(roc_auc_score(s["label"], s["logit"]))
    return {k: {"film_auc_lo": np.percentile(d, 2.5), "film_auc_hi": np.percentile(d, 97.5)}
            for k, d in draws.items()}


def cross_validate(units, feats, films, k=5, repeats=5, seed=0, C=1.0):
    """Repeated k-fold CV over films. Each unit's held-out logits are averaged over the
    repeats, then scored at song and film level. Returns (metrics dict, film table,
    mean standardized coefficients)."""
    X = lambda d: d[feats].replace([np.inf, -np.inf], np.nan).fillna(0).values
    reps, per_rep, coef_sum, n_fit, n_train = [], [], 0, 0, []
    for rep in range(repeats):
        rep_units = []
        for held in cv_folds(films, k, seed + rep):
            is_ev = units["imdb_id"].isin(held)
            tr, ev = units[~is_ev], units[is_ev]
            clf = fit(X(tr), tr["label"].values, C)
            n_train.append(len(tr))
            rep_units.append(ev.assign(logit=clf.decision_function(X(ev)), rep=rep))
            coef_sum = coef_sum + clf.named_steps["logisticregression"].coef_[0]
            n_fit += 1
        u = pd.concat(rep_units)
        reps.append(u)
        per_rep.append(metrics(*to_films(u))["film_auc"])
    u = pd.concat(reps)
    key = ["clip_id", "start_s"]
    avg = u.groupby(key, as_index=False).agg(**{c: (c, "first") for c in u.columns if c not in key + ["logit", "rep"]},
                                             logit=("logit", "mean"))
    songs, film_scores = to_films(avg)
    m = {**metrics(songs, film_scores), "film_auc_repeat_mean": float(np.mean(per_rep)),
         "film_auc_repeat_sd": float(np.std(per_rep)), "train_units": int(np.mean(n_train))}
    return m, film_scores, pd.Series(coef_sum / n_fit, index=feats)
