"""Shallow-only predictors, analytical estimators and a shape-constrained curve model."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.special import expit, gammaln
from scipy.stats import binom
from sklearn.preprocessing import StandardScaler


DEPTH = 2000
BUDGETS = np.array([3000, 4000, 8000, 16000])
EXTRA = BUDGETS / DEPTH - 1
FEATURES = [
    "richness",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5_6",
    "f7_10",
    "f11_20",
    "f21_50",
    "top1",
    "top10",
    "entropy",
    "half_richness",
]
TARGETS = [f"gain_{n}" for n in BUDGETS]
RATE_GRID = np.array([0.035, 0.16, 0.6, 1.8, 5.0])


def shallow_features(pilot):
    positive = pilot[pilot > 0]
    f = np.bincount(positive, minlength=52)
    n = int(positive.sum())
    counts = positive / n
    top10 = np.partition(positive, -min(10, len(positive)))[-10:]
    # Exact expected richness for a Bernoulli half-thinning of the pilot, conditional on its counts.
    half_richness = np.sum(1 - np.exp2(-positive.astype(float)))
    out = dict(
        zip(
            FEATURES,
            [
                len(positive),
                f[1],
                f[2],
                f[3],
                f[4],
                f[5:7].sum(),
                f[7:11].sum(),
                f[11:21].sum(),
                f[21:51].sum(),
                positive.max() / n,
                top10.sum() / n,
                -np.dot(counts, np.log(counts)),
                half_richness,
            ],
        )
    )
    return out


def analytical(pilot, extra):
    positive = pilot[pilot > 0]
    n = int(positive.sum())
    f = np.bincount(positive, minlength=5)
    f1, f2 = float(f[1]), float(f[2])
    f0 = (n - 1) / n * (f1**2 / (2 * f2) if f2 else f1 * (f1 - 1) / 2)
    inext = (
        -f0 * np.expm1(n * extra * np.log1p(-f1 / (n * f0 + f1)))
        if f0 > 0
        else np.zeros(len(extra))
    )
    sgt = []
    for t in extra:
        if t <= 1:
            j = np.arange(1, len(f))
            estimate = -np.dot(np.power(-t, j), f[1:])
        else:
            k = int(np.floor(0.5 * np.log(n * t * t / (t - 1)) / np.log(3)))
            j = np.arange(1, min(k + 1, len(f)))
            estimate = -np.dot(np.power(-t, j) * binom.sf(j - 1, k, 2 / (t + 2)), f[j])
        sgt.append(np.clip(estimate, 0, n * t))
    # Per-sample mixture comparator using the same rates as the supervised curve.
    # Unknown amplitudes are the expected number still unseen at the pilot depth.
    order = np.arange(1, 11)
    phi = np.bincount(positive, minlength=11)[order]
    moments = np.exp(np.outer(order, np.log(RATE_GRID)) - gammaln(1 + order)[:, None])
    scale = np.sqrt(phi + 1)
    amp, _ = nnls(moments / scale[:, None], phi / scale)
    mixture = np.clip(amp @ -np.expm1(-np.outer(RATE_GRID, extra)), 0, n * extra)
    return inext, sgt, mixture


def make_challenges(meta, packed, repetitions=4, seed=20261201, include_other=False):
    values, offsets = packed["counts"], packed["offsets"]
    rows = []
    for i, sample in enumerate(meta.itertuples(index=False)):
        if (sample.cohort == "other_2018_19" and not include_other) or sample.assigned < 8000:
            continue
        original = values[offsets[i] : offsets[i + 1]].astype(np.int64)
        for rep in range(repetitions):
            # The seed depends on sample identity, so additions to a release do not shift other draws.
            rng = np.random.default_rng([seed, int(sample.sample[1:9], 16), rep])
            observed = rng.multivariate_hypergeometric(original, DEPTH)
            row = {
                "sample": sample.sample,
                "group": sample.group,
                "cohort": sample.cohort,
                "year": sample.year,
                "draw": rep,
                **shallow_features(observed),
            }
            ie, gt, mix = analytical(observed, EXTRA)
            previous = DEPTH
            for j, budget in enumerate(BUDGETS):
                row[f"inext_{budget}"] = ie[j]
                row[f"sgt_{budget}"] = gt[j]
                row[f"mix_{budget}"] = mix[j]
                if budget > sample.assigned:
                    row[TARGETS[j]] = np.nan
                    continue
                observed += rng.multivariate_hypergeometric(
                    original - observed, int(budget - previous)
                )
                row[TARGETS[j]] = np.count_nonzero(observed) - row["richness"]
                previous = budget
            rows.append(row)
    return pd.DataFrame(rows)


class DiscoveryCurve:
    """Learn nonnegative amplitudes on a fixed Poisson-detection rate grid.

    Each resulting finite-depth gain curve starts at zero and is increasing and
    concave. Optional penalties shrink its first two derivatives toward the
    pilot singleton and doubleton identities in the Poisson sampling model.
    """

    rates = RATE_GRID

    def __init__(self, moments=True, conditional=True):
        self.moments = moments
        self.conditional = conditional
        self.scaler = StandardScaler()

    def _design(self, frame, fit=False):
        size = frame.richness.to_numpy(float)
        if not self.conditional:
            return np.ones((len(size), 1)), size
        freq = (
            frame[["f1", "f2", "f3", "f4", "f5_6", "f7_10", "f11_20", "f21_50"]].to_numpy()
            / size[:, None]
        )
        shape = np.c_[
            np.log(size),
            freq,
            frame[["top1", "top10", "entropy"]].to_numpy(),
            frame.half_richness / size,
        ]
        normalized = self.scaler.fit_transform(shape) if fit else self.scaler.transform(shape)
        return np.c_[np.ones(len(size)), np.clip(normalized, -8, 8)], size

    def fit(self, frame, horizons=None):
        x, size = self._design(frame, fit=True)
        active = np.arange(len(EXTRA)) if horizons is None else np.asarray(horizons, dtype=int)
        times = EXTRA[active]
        y = frame[[TARGETS[j] for j in active]].to_numpy(float) / size[:, None]
        mask = np.isfinite(y)
        y = np.nan_to_num(y)
        basis = -np.expm1(-np.outer(self.rates, times))
        # Give each horizon weight; the extra 8x level has fewer available draws.
        weights = mask / np.maximum(mask.sum(axis=0), 1) / (1 + times)[None, :]
        if self.moments:
            moment_y = frame[["f1", "f2"]].to_numpy() * np.array([1.0, 2.0]) / size[:, None]
            y = np.column_stack([y, moment_y])
            basis = np.c_[basis, self.rates, self.rates**2]
            weights = np.c_[
                weights, np.broadcast_to(np.array([0.18, 0.018]) / len(size), (len(size), 2))
            ]
        coef_shape = (x.shape[1], len(self.rates))
        initial = np.zeros(coef_shape)
        initial[0] = [-1.1, -1.9, -2.0, -3.3, -5.5]

        def objective(params):
            beta = params.reshape(coef_shape)
            z = x @ beta
            amplitude = np.logaddexp(0, z)
            error = amplitude @ basis - y
            penalty = 0.00018
            loss = np.sum(weights * error**2) + penalty * np.sum(beta[1:] ** 2)
            grad = x.T @ (2 * (weights * error @ basis.T) * expit(z))
            grad[1:] += 2 * penalty * beta[1:]
            return loss, grad.ravel()

        opt = minimize(
            objective,
            initial.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 2e-10, "gtol": 1e-6},
        )
        if not np.isfinite(opt.fun):
            raise ArithmeticError(opt.message)
        self.status = {
            "converged": bool(opt.success),
            "iterations": int(opt.nit),
            "message": str(opt.message),
        }
        self.beta = opt.x.reshape(coef_shape)
        return self

    def predict(self, frame, extra=EXTRA):
        x, size = self._design(frame)
        amplitude = np.logaddexp(0, x @ self.beta) * size[:, None]
        return np.minimum(amplitude @ -np.expm1(-np.outer(self.rates, extra)), DEPTH * extra)
