"""Grouped development, nested stacking and frozen later-cohort evaluation."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import nnls
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from discovery_curves import BUDGETS, EXTRA, FEATURES, TARGETS, DiscoveryCurve, make_challenges


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PRIMARY = "gain_8000"
PROPOSED = "Spectrum curve + moments"
STACK = "Geographic OOF stack"
STACK_BASES = ("Ridge", "Extra trees", "RBF SVR", "Histogram boosting")
SEED = 9207


def models():
    def scaled(reg):
        return make_pipeline(StandardScaler(), reg)

    learners = {
        "OLS": scaled(LinearRegression()),
        "Ridge": scaled(Ridge(alpha=12)),
        "Lasso": scaled(Lasso(alpha=0.12, max_iter=8000)),
        "Elastic net": scaled(ElasticNet(alpha=0.12, l1_ratio=0.45, max_iter=8000)),
        "Bayesian ridge": scaled(BayesianRidge()),
        "Huber": scaled(HuberRegressor(max_iter=600)),
        "PLS": scaled(PLSRegression(n_components=7, scale=False)),
        "kNN": scaled(KNeighborsRegressor(n_neighbors=20, weights="distance")),
        "RBF kernel ridge": scaled(KernelRidge(alpha=1.5, kernel="rbf", gamma=0.018)),
        "RBF SVR": scaled(SVR(C=100, gamma=0.025, epsilon=3)),
        "CART": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=SEED),
        "Random forest": RandomForestRegressor(
            n_estimators=120, max_features=0.8, min_samples_leaf=5, n_jobs=2, random_state=SEED
        ),
        "Extra trees": ExtraTreesRegressor(
            n_estimators=120, max_features=0.85, min_samples_leaf=4, n_jobs=2, random_state=SEED
        ),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=120, max_depth=2, min_samples_leaf=8, learning_rate=0.06, random_state=SEED
        ),
        "Histogram boosting": HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=12,
            min_samples_leaf=14,
            l2_regularization=1,
            early_stopping=False,
            random_state=SEED,
        ),
        "AdaBoost": AdaBoostRegressor(n_estimators=65, learning_rate=0.06, random_state=SEED),
        "MLP": TransformedTargetRegressor(
            regressor=scaled(
                MLPRegressor(
                    hidden_layer_sizes=(32,),
                    max_iter=3500,
                    tol=0.0003,
                    alpha=1.5,
                    solver="lbfgs",
                    random_state=SEED,
                )
            ),
            transformer=StandardScaler(),
        ),
        "XGBoost": XGBRegressor(
            n_estimators=130,
            max_depth=3,
            learning_rate=0.06,
            reg_lambda=3,
            n_jobs=2,
            random_state=SEED,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=120,
            num_leaves=15,
            min_child_samples=18,
            learning_rate=0.05,
            verbosity=-1,
            n_jobs=2,
            random_state=SEED,
        ),
        "CatBoost": CatBoostRegressor(
            iterations=170,
            depth=4,
            learning_rate=0.08,
            l2_leaf_reg=6,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
            random_seed=SEED,
        ),
    }
    assert len(learners) == 20
    return learners


def scores(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "R2_gain": r2_score(y, p),
        "bias": np.mean(p - y),
    }


def ids(frame):
    return frame[["sample", "group", "year", "draw", "richness"]].reset_index(drop=True).copy()


def fit_fold(train, test, split, fold, status):
    # Multiple challenges for the same biological sample always stay together.
    train = train.loc[train.draw < 2].reset_index(drop=True)
    x = train[FEATURES].to_numpy()
    y = train[PRIMARY].to_numpy()
    xt = test[FEATURES].to_numpy()
    met = ids(test)
    met[PRIMARY] = test[PRIMARY].to_numpy()
    met["split"] = split
    met["fold"] = fold
    train_scores = []
    bench = models()

    def add(name, p, pt):
        met[name] = np.clip(np.ravel(pt), 0, 6000)
        train_scores.append(
            {
                "model": name,
                "split": split,
                "fold": fold,
                **scores(y, np.clip(np.ravel(p), 0, 6000)),
            }
        )

    add("Training mean", np.repeat(y.mean(), len(y)), np.repeat(y.mean(), len(test)))
    add("Zero gain", np.zeros(len(y)), np.zeros(len(test)))
    for title, col in [
        ("iNEXT q0", "inext_8000"),
        ("Smoothed Good–Toulmin", "sgt_8000"),
        ("Within-sample Poisson mixture", "mix_8000"),
    ]:
        add(title, train[col], test[col])
    for name, estimator in bench.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(x, y)
        for warning in caught:
            if issubclass(warning.category, ConvergenceWarning):
                status.append(
                    {
                        "model": name,
                        "split": split,
                        "fold": fold,
                        "converged": False,
                        "message": str(warning.message)[:170],
                    }
                )
        add(name, estimator.predict(x), estimator.predict(xt))
    inner = GroupKFold(4)
    oof = np.zeros((len(y), len(STACK_BASES)))
    for ii, jj in inner.split(x, y, train.group):
        assert set(train.group.iloc[ii]).isdisjoint(train.group.iloc[jj])
        for j, name in enumerate(STACK_BASES):
            reg = clone(bench[name]).fit(x[ii], y[ii])
            oof[jj, j] = reg.predict(x[jj]).ravel()
    # Nonnegative fold-honest weights with sum one (enforced to numerical tolerance).
    weights = nnls(np.vstack([oof, np.full((1, len(STACK_BASES)), 1e6)]), np.r_[y, 1e6])[0]
    weights /= weights.sum()
    stack_train = np.column_stack([bench[n].predict(x).ravel() for n in STACK_BASES]) @ weights
    add(STACK, stack_train, met[list(STACK_BASES)].to_numpy() @ weights)
    status.append(
        {"split": split, "fold": fold, "model": STACK, "weights": dict(zip(STACK_BASES, weights))}
    )
    curves = []
    for name, use_moments, conditional in [
        (PROPOSED, True, True),
        ("Spectrum curve, no moments", False, True),
        ("Common curve by richness", True, False),
    ]:
        model = DiscoveryCurve(use_moments, conditional).fit(train)
        yp = model.predict(test)
        add(name, model.predict(train)[:, 2], yp[:, 2])
        status.append({"split": split, "fold": fold, "model": name, **model.status})
        derivative = (
            np.diff(np.c_[np.zeros(len(yp)), yp], axis=1) / np.diff(np.r_[0, EXTRA])[None, :]
        )
        assert (
            (yp >= 0).all()
            and (derivative >= -1e-8).all()
            and (np.diff(derivative, axis=1) <= 1e-8).all()
        )
        for j, b in enumerate(BUDGETS):
            h = ids(test)
            h["model"] = name
            h["budget"] = b
            h["truth"] = test[TARGETS[j]].to_numpy()
            h["pred"] = yp[:, j]
            curves.append(h)
    for name, stem in [
        ("iNEXT q0", "inext"),
        ("Smoothed Good–Toulmin", "sgt"),
        ("Within-sample Poisson mixture", "mix"),
    ]:
        for j, b in enumerate(BUDGETS):
            h = ids(test)
            h["model"] = name
            h["budget"] = b
            h["truth"] = test[TARGETS[j]].to_numpy()
            h["pred"] = test[f"{stem}_{b}"].to_numpy()
            curves.append(h)
    return (
        met,
        pd.concat(curves).assign(split=split, fold=fold).dropna(subset=["truth"]),
        train_scores,
    )


def summarize(pred, curves, tr_metrics, dev_groups):
    meta = ["sample", "group", "year", "draw", "richness", PRIMARY, "split", "fold"]
    names = [n for n in pred.columns if n not in meta]
    metrics = []
    fold_metrics = []
    for split, p in pred.groupby("split"):
        for n in names:
            y = p[PRIMARY].to_numpy()
            yhat = p[n].to_numpy()
            stats = scores(y, yhat)
            rg = (p[n] - p[PRIMARY]).abs().groupby(p.group).mean().mean()
            metrics.append(
                {
                    "split": split,
                    "model": n,
                    "samples": p["sample"].nunique(),
                    "groups": p.group.nunique(),
                    **stats,
                    "country_macro_MAE": rg,
                    "R2_cumulative": r2_score(p.richness + y, p.richness + yhat),
                }
            )
        for fold, n in ((f, n) for f in p.fold.unique() for n in names):
            a = p.loc[p.fold == fold]
            fold_metrics.append(
                {"split": split, "fold": fold, "model": n, **scores(a[PRIMARY], a[n])}
            )
    sm = pd.DataFrame(metrics)
    fm = pd.DataFrame(fold_metrics)
    cv = (
        fm.loc[fm.split.eq("country_OOF")]
        .groupby("model")
        .R2_gain.agg(["mean", "min"])
        .rename(columns={"mean": "CV_mean_fold_R2", "min": "CV_min_fold_R2"})
    )
    tr = pd.DataFrame(tr_metrics)
    train = tr.loc[tr.split.eq("later_holdout")].set_index("model").R2_gain.rename("full_train_R2")
    sm = sm.join(cv, on="model").join(train, on="model")
    sm["full_train_minus_eval_R2"] = sm.full_train_R2 - sm.R2_gain
    sm.sort_values(["split", "MAE"]).to_csv(OUT / "benchmark.csv", index=False)
    fm.to_csv(OUT / "fold_metrics.csv", index=False)
    horizon = []
    for (split, b, n), p in curves.groupby(["split", "budget", "model"]):
        horizon.append(
            {
                "split": split,
                "budget": int(b),
                "model": n,
                "samples": p["sample"].nunique(),
                "mean_observed_gain": p.truth.mean(),
                **scores(p.truth.to_numpy(), p.pred.to_numpy()),
            }
        )
    pd.DataFrame(horizon).to_csv(OUT / "horizons.csv", index=False)
    # Lock conventional winner using the local out-of-fold MAE only.
    cv_table = sm.loc[sm.split.eq("country_OOF") & sm.model.isin(models())]
    winner = cv_table.sort_values("MAE").model.iloc[0]
    comparisons = []
    bins = []
    rng = np.random.default_rng(68107)
    for split, p in pred.groupby("split"):
        for name in [
            "iNEXT q0",
            "Smoothed Good–Toulmin",
            "Within-sample Poisson mixture",
            "Common curve by richness",
            "Spectrum curve, no moments",
            winner,
            STACK,
        ]:
            a = (p[PROPOSED] - p[PRIMARY]).abs()
            b = (p[name] - p[PRIMARY]).abs()
            blocks = (
                pd.DataFrame({"ours": a, "other": b, "group": p.group})
                .groupby("group")[["ours", "other"]]
                .sum()
                .to_numpy()
            )
            indices = rng.integers(0, len(blocks), (2000, len(blocks)))
            boot = blocks[indices].sum(axis=1)
            ci = np.quantile(100 * (1 - boot[:, 0] / boot[:, 1]), [0.025, 0.975])
            comparisons.append(
                {
                    "split": split,
                    "against": name,
                    "MAE_change_pct_positive_better": 100 * (1 - a.mean() / b.mean()),
                    "low95": ci[0],
                    "high95": ci[1],
                    "draw_win_fraction": float((a < b).mean()),
                }
            )
        if split == "later_holdout":
            for label, s in p.groupby(
                np.where(p.group.isin(dev_groups), "seen_geographic_block", "new_geographic_block")
            ):
                for n in [PROPOSED, "iNEXT q0", winner, STACK]:
                    bins.append(
                        {
                            "stratum": label,
                            "model": n,
                            "samples": s["sample"].nunique(),
                            "groups": s.group.nunique(),
                            **scores(s[PRIMARY], s[n]),
                        }
                    )
    pd.DataFrame(comparisons).to_csv(OUT / "paired_bootstrap.csv", index=False)
    pd.DataFrame(bins).to_csv(OUT / "later_geography.csv", index=False)
    return winner


def main():
    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(ROOT / "data/samples.csv")
    status = []
    with np.load(ROOT / "data/anonymous_counts.npz") as packed:
        df = make_challenges(meta, packed)
    dev = df.loc[df.cohort.eq("local_2022")].reset_index(drop=True)
    later = df.loc[df.cohort.eq("later_2020_21")].reset_index(drop=True)
    assert set(dev["sample"]).isdisjoint(later["sample"]) and dev.year.max() < later.year.min()
    assert not set(FEATURES).intersection(
        ["sample", "group", "year", "cohort", "draw", "assigned", *TARGETS]
    )
    pred = []
    curves = []
    tr = []
    for fold, (aa, bb) in enumerate(GroupKFold(5).split(dev, groups=dev.group), start=1):
        train = dev.iloc[aa]
        test = dev.iloc[bb]
        assert set(train.group).isdisjoint(test.group)
        print("country fold", fold, train["sample"].nunique(), test["sample"].nunique(), flush=True)
        p, c, t = fit_fold(train, test, "country_OOF", fold, status)
        pred.append(p)
        curves.append(c)
        tr += t
    print("frozen later cohort", later["sample"].nunique(), flush=True)
    p, c, t = fit_fold(dev, later, "later_holdout", 0, status)
    pred.append(p)
    curves.append(c)
    tr += t
    P = pd.concat(pred, ignore_index=True)
    C = pd.concat(curves, ignore_index=True)
    assert not P.duplicated(["sample", "draw"]).any() and len(P) == len(dev) + len(later)
    P.to_csv(OUT / "predictions.csv.gz", index=False, float_format="%.9g")
    C.to_csv(OUT / "curve_predictions.csv.gz", index=False, float_format="%.9g")
    best = summarize(P, C, tr, set(dev.group))
    spec = {
        "sklearn": sklearn_version,
        "conventional_models": list(models()),
        "fixed_cv_best_MAE": best,
        "pilot": 2000,
        "budgets": BUDGETS.tolist(),
        "train_draws": 2,
        "evaluation_draws": 4,
        "optimizer_and_stack": status,
    }
    (OUT / "run_details.json").write_text(
        json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("complete", best, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
