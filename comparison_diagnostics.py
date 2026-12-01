"""Compare rankings on identical specimens and separate reporting from direction.

Every outcome is aggregate richness in an anonymous count table. Coordinates are
used only to construct and resample comparison sets; none are exported.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_counts import DATA, RESULTS
from rank_reproducibility import CURVE, expected_richness, pair_frame, visit_metadata

Q = 0.90
SUMMARY = [
    "raw_error",
    "curve_error",
    "common_direction",
    "changed_selection",
    "total_gain",
    "common_fraction",
    "corrected_on_common",
    "harmed_on_common",
    "departing_error_mass",
    "entering_error_mass",
]


class Draw:
    def __init__(self, rows, locations, samples_to_unit, days):
        self.left = rows["first"].map(samples_to_unit).to_numpy(dtype=int)
        self.right = rows["second"].map(samples_to_unit).to_numpy(dtype=int)
        edges = np.minimum(self.left, self.right) * len(locations) + np.maximum(
            self.left, self.right
        )
        _, edge_index, edge_size = np.unique(edges, return_inverse=True, return_counts=True)
        self.equal_edge_weight = 1.0 / edge_size[edge_index]
        self.fold = rows["fold"].to_numpy()
        self.raw = rows.shallow.to_numpy()
        self.curve = rows.spectrum_curve.to_numpy()
        self.truth = rows.truth.to_numpy()
        self.scores = [self.raw, self.curve]
        self.bins = [np.unique(np.abs(s), return_inverse=True) for s in self.scores]
        self.loss = [(s * self.truth <= 0).astype(float) for s in self.scores]
        gap = np.searchsorted([5, 20, 50, 100], np.abs(self.raw), side="left")
        lag = (rows["first"].map(days) - rows["second"].map(days)).abs().dt.days
        assert (lag > 0).all() and len(locations) > 0
        lag = np.searchsorted([30, 180, 365], lag, side="left")
        self.gap, self.joint = gap, 4 * gap + lag

    def sample_weights(self, multiplicity):
        left, right = multiplicity[self.left], multiplicity[self.right]
        return np.where(self.left == self.right, left, left * right).astype(float)

    @staticmethod
    def selected(bins, weights, q):
        values, codes = bins
        mass = np.bincount(codes, weights=weights, minlength=len(values))
        total = weights.sum()
        if total <= 0:
            raise ValueError("Empty comparison set")
        target = q * total
        cum = np.cumsum(mass[::-1])
        k = min(np.searchsorted(cum, target, side="left"), len(cum) - 1)
        cut = len(mass) - 1 - k
        if values[cut] <= 0:
            raise ValueError("Requested coverage requires giving a direction to a tied score")
        previous = cum[k - 1] if k else 0.0
        fraction = np.clip((target - previous) / mass[cut], 0.0, 1.0)
        return (codes > cut).astype(float) + (codes == cut) * fraction

    def components(self, weights, q=Q):
        a, b = [self.selected(bins, weights, q) for bins in self.bins]
        common = np.minimum(a, b)
        r, m = self.loss
        denom = weights.sum() * q

        # Positive components mean that the spectrum forecast reduced errors.
        def rate(x):
            return np.sum(weights * x) / denom

        corrected = rate(common * np.maximum(r - m, 0))
        harmed = rate(common * np.maximum(m - r, 0))
        direction = corrected - harmed
        departing, entering = rate((a - common) * r), rate((b - common) * m)
        selection = departing - entering
        raw_error, curve_error = rate(a * r), rate(b * m)
        if abs(raw_error - curve_error - direction - selection) > 1e-10:
            raise ArithmeticError("Unbalanced direction and selection terms")
        return np.array(
            [
                raw_error,
                curve_error,
                direction,
                selection,
                raw_error - curve_error,
                rate(common),
                corrected,
                harmed,
                departing,
                entering,
            ]
        )


def pair_sets(data, visits):
    same = pair_frame(data, "gain_8000", visits, "same")
    members = sorted(set(same["first"]) | set(same["second"]))
    pool = data.loc[data["sample"].isin(members)]
    different = pair_frame(pool, "gain_8000", visits, "different")
    assert set(different["first"]) | set(different["second"]) == set(members)
    locations = np.sort(visits.loc[members, "loc"].unique())
    indices = pd.Series(range(len(locations)), index=locations)
    units = visits["loc"].map(indices)
    fold = pool.drop_duplicates("sample").set_index("sample").fold
    assignment = pd.DataFrame(
        {"unit": units.loc[members], "fold": fold.loc[members]}
    ).drop_duplicates()
    assert assignment.unit.is_unique
    folds = assignment.set_index("unit").reindex(range(len(locations))).fold.to_numpy()

    def pack(df):
        return [Draw(z, locations, units, visits.day) for _, z in df.groupby("draw")]

    return pack(same), pack(different), folds, len(members)


def transport_weights(same, other, ws, wo, adjustment):
    if adjustment == "unadjusted":
        return ws, wo, 1.0
    if adjustment == "equal_location_units":
        return ws * same.equal_edge_weight, wo * other.equal_edge_weight, 1.0
    a, b = (same.gap, other.gap) if adjustment == "gap" else (same.joint, other.joint)
    hs = np.bincount(a, weights=ws, minlength=20)
    ho = np.bincount(b, weights=wo, minlength=20)
    use = (hs > 0) & (ho > 0)
    mult = np.divide(hs, ho, out=np.zeros(20), where=use)
    overlap = ws * use[a]
    return overlap, wo * mult[b], overlap.sum() / ws.sum()


def analyze_context(cohort, data, visits, iterations, rng):
    same, other, folds, members = pair_sets(data, visits)
    blocks = len(folds)
    adjustments = ["unadjusted", "equal_location_units", "gap", "gap_and_lag"]

    def evaluate(mult):
        vals = np.empty((len(adjustments), len(same), 2, len(SUMMARY)))
        support = np.empty((len(adjustments), len(same)))
        for k, (s, o) in enumerate(zip(same, other)):
            ws, wo = s.sample_weights(mult), o.sample_weights(mult)
            for t, name in enumerate(adjustments):
                x, y, support[t, k] = transport_weights(s, o, ws, wo, name)
                vals[t, k] = [s.components(x), o.components(y)]
        return vals.mean(axis=1), support.mean(axis=1)

    estimate, support = evaluate(np.ones(blocks))
    samples = []
    for _ in range(iterations):
        mult = np.zeros(blocks, dtype=int)
        for f in np.unique(folds):
            mask = folds == f
            size = mask.sum()
            mult[mask] = rng.multinomial(size, np.full(size, 1 / size))
        val, _ = evaluate(mult)
        samples.append(val)
    samples = np.stack(samples)
    rows = []
    common = dict(
        cohort=cohort,
        samples=members,
        locations=blocks,
        same_pairs=len(same[0].raw),
        between_pairs=len(other[0].raw),
        bootstrap_draws=iterations,
    )
    for j, name in enumerate(adjustments):
        for k, which in enumerate(["within", "between", "between_minus_within"]):
            est = estimate[j, k] if k < 2 else estimate[j, 1] - estimate[j, 0]
            draws = samples[:, j, k] if k < 2 else samples[:, j, 1] - samples[:, j, 0]
            for col, key in enumerate(SUMMARY):
                lo, hi = np.quantile(draws[:, col], [0.025, 0.975])
                rows.append(
                    dict(
                        **common,
                        adjustment=name,
                        setting=which,
                        metric=key,
                        estimate=est[col],
                        low95=lo,
                        high95=hi,
                        within_pair_mass_supported=support[j],
                    )
                )
    coverage_rows = []
    for q in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        for setting, frames in [("within", same), ("between", other)]:
            means = np.mean(
                [draw.components(np.ones(len(draw.raw)), q=q) for draw in frames], axis=0
            )
            coverage_rows.append(
                dict(cohort=cohort, setting=setting, report_fraction=q, **dict(zip(SUMMARY, means)))
            )
    return rows, coverage_rows


def sample_spectra(predictions):
    meta = pd.read_csv(DATA / "samples.csv")
    packed = np.load(DATA / "anonymous_counts.npz")
    late = predictions.loc[
        predictions.split.eq("later_holdout") & predictions.draw.eq(0)
    ].set_index("sample")
    depths = [2000, 3000, 4000, 5000, 6000, 7000, 8000]
    rows = []
    for i, sample in enumerate(meta["sample"]):
        if sample not in late.index:
            continue
        c = packed["counts"][packed["offsets"][i] : packed["offsets"][i + 1]].astype(np.int64)
        rng = np.random.default_rng([20261201, int(sample[1:9], 16), 0])
        p = rng.multivariate_hypergeometric(c, 2000)
        n = (p > 0).sum()
        assert n == late.loc[sample, "richness"]
        bins = np.histogram(
            p[p > 0], bins=[0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 10.5, 20.5, 50.5, np.inf]
        )[0]
        row = dict(
            sample=sample,
            shallow=n,
            observed_gain=late.loc[sample, "gain_8000"],
            predicted_gain=late.loc[sample, CURVE],
        )
        row.update({f"freq_{j}": v / n for j, v in enumerate(bins)})
        row.update({f"mean_{d}": expected_richness(c, d) for d in depths})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["richness_band"] = pd.qcut(out.shallow, 10, duplicates="drop", labels=False)
    # Use pooled within-decile fractional ranks. Average tied singleton shares.
    r = out.groupby("richness_band").freq_0.rank(pct=True, method="average")
    out["singleton_group"] = np.select(
        [r <= 0.25, r > 0.75], ["lower quartile", "upper quartile"], default="middle"
    )
    assert np.allclose(out.filter(regex="^freq_").sum(axis=1), 1)
    out.to_csv(RESULTS / "figure_spectrum_profiles.csv.gz", index=False)


def main(cache, iterations):
    p = pd.read_csv(RESULTS / "predictions.csv.gz")
    visits = visit_metadata(cache)
    rows, coverage_rows = [], []
    for name, cohort in p.groupby("split"):
        values, coverage = analyze_context(
            name, cohort, visits, iterations, np.random.default_rng(419857)
        )
        rows.extend(values)
        coverage_rows.extend(coverage)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "comparison_components.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(RESULTS / "comparison_coverage_components.csv", index=False)
    print(
        table.loc[
            (table.setting == "between_minus_within") & (table.metric == "total_gain"),
            [
                "cohort",
                "samples",
                "locations",
                "same_pairs",
                "between_pairs",
                "adjustment",
                "estimate",
                "low95",
                "high95",
                "within_pair_mass_supported",
            ],
        ]
        .round(4)
        .to_string(index=False)
    )
    sample_spectra(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cache",
        type=Path,
        default=Path(os.getenv("LOCALAPPDATA", Path.home())) / "sewage_spectrum_cache",
    )
    ap.add_argument("--iterations", type=int, default=1000)
    args = ap.parse_args()
    main(args.cache, args.iterations)
