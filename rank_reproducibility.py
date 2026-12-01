"""Check which apparent differences in sewage richness can be reproduced.

All endpoints and predictions use anonymous sample-level richness. Coordinates
are used only to match repeat observations and are never written to the output.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from prepare_counts import DATA, META_NAME, META_URL, RESULTS, retrieve, token


CURVE = "Spectrum curve + moments"
METHODS = {"shallow": None, "spectrum_curve": CURVE, "huber": "Huber", "inext": "iNEXT q0"}
TARGET_ERROR = 0.05


def expected_richness(counts, depth):
    """Hypergeometric expectation for a finite published count table."""
    n = int(np.sum(counts))
    if not 0 <= depth <= n:
        raise ValueError("Depth exceeds observed fragments")
    values, freq = np.unique(counts, return_counts=True)
    left = n - values.astype(np.int64)
    valid = left >= depth
    detection = np.ones(len(values))
    # Products of the absence probabilities, evaluated on the log scale.
    log_absent = (
        gammaln(left[valid] + 1) - gammaln(left[valid] - depth + 1)
        - (gammaln(n + 1) - gammaln(n - depth + 1))
    )
    detection[valid] = -np.expm1(np.minimum(log_absent, 0))
    return float(np.dot(freq, detection))


def finite_profiles(sample_ids):
    packed = np.load(DATA / "anonymous_counts.npz")
    samples = pd.read_csv(DATA / "samples.csv")
    values, offsets = packed["counts"], packed["offsets"]
    assert len(offsets) == len(samples) + 1
    rows = {}
    for idx, sample in enumerate(samples["sample"]):
        if sample in sample_ids:
            counts = values[offsets[idx]:offsets[idx+1]]
            rows[sample] = [expected_richness(counts, m) for m in (2000, 8000)]
    assert set(rows) == set(sample_ids)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["e2", "e8"])


def visit_metadata(cache):
    path = retrieve(cache, META_NAME, META_URL, "sha256",
                    "2d7627aa46718f87c3ba5b49c2a46293256f843a1346bfca3be57b7f66f79489")
    source = pd.read_excel(path, sheet_name="SD1 Sample metadata")
    visits = source.loc[source.isolation_source.eq("wastewater")].copy()
    date = visits.collection_date.astype(str)
    valid = date.str.fullmatch(r"\d{4}-\d\d-\d\d(?: 00:00:00)?")
    visits["day"] = pd.to_datetime(date.str[:10].where(valid), format="%Y-%m-%d", errors="coerce")
    keys = ["country", "lat", "lon", "day"]
    unique = visits.groupby("genepid")[keys].nunique(dropna=False).eq(1).all(axis=1)
    visits = visits.loc[visits.genepid.isin(unique.index[unique])].drop_duplicates("genepid")
    visits = visits.dropna(subset=keys)
    visits = visits.loc[visits.lat.between(-90, 90) & visits.lon.between(-180, 180)]
    visits["loc"] = visits.groupby(["country", "lat", "lon"]).ngroup()
    visits["sample"] = visits.genepid.map(lambda x: token("s", x))
    return visits.set_index("sample")[["loc", "day"]]


def pair_frame(frame, endpoint, visits, visit_relation=None):
    blocks = []
    for (fold, draw), group in frame.groupby(["fold", "draw"]):
        block = group.set_index("sample").sort_index().join(visits)
        i, j = np.triu_indices(len(block), 1)
        if visit_relation is not None:
            loc = block["loc"].to_numpy()
            date = block["day"].to_numpy()
            known = np.isfinite(loc[i]) & np.isfinite(loc[j]) & ~pd.isna(date[i]) & ~pd.isna(date[j])
            if visit_relation == "same":
                location_match = loc[i] == loc[j]
            elif visit_relation == "different":
                location_match = loc[i] != loc[j]
            else:
                raise ValueError("Unknown coordinate pairing")
            ok = known & location_match & (date[i] != date[j])
            i, j = i[ok], j[ok]
        raw = block.richness.to_numpy()
        truth = raw + block[endpoint].to_numpy()
        if np.isnan(truth).any():
            raise ValueError("An unobserved endpoint entered the denominator")
        ids = block.index.to_numpy()
        part = {
            "fold": fold, "draw": draw, "first": ids[i], "second": ids[j],
            "loc": block["loc"].to_numpy()[i],
            "truth": truth[i] - truth[j],
        }
        for method, col in METHODS.items():
            score = raw if col is None else raw + block[col].to_numpy()
            part[method] = score[i] - score[j]
        blocks.append(pd.DataFrame(part))
    return pd.concat(blocks, ignore_index=True)


def threshold(pairs, method):
    # Smallest integer score gap meeting the error target maximizes coverage.
    score = pairs[method].to_numpy()
    incorrect = score * pairs.truth.to_numpy() <= 0
    bins = np.floor(np.abs(score)).astype(int)
    counts = np.bincount(bins)[::-1].cumsum()[::-1]
    errors = np.bincount(bins, weights=incorrect)[::-1].cumsum()[::-1]
    ok = np.flatnonzero((counts > 0) & (errors <= TARGET_ERROR * counts))
    positive = ok[ok >= 1]
    if not len(positive):
        raise ValueError("No positive score gap met the development target")
    return int(positive[0])


def rank_summary(pairs, method, margin, population, location_boot=None):
    score = pairs[method].to_numpy()
    keep = np.abs(score) >= margin
    wrong = (score * pairs.truth.to_numpy() <= 0) & keep
    flipped = (score * pairs.truth.to_numpy() < 0) & keep
    unique = pairs.loc[pairs.draw.eq(pairs.draw.min())]
    row = dict(population=population, method=method, margin=margin,
               samples=len(set(unique["first"]) | set(unique["second"])), distinct_pairs=len(unique),
               pair_draws=len(pairs), reported_pair_draws=int(keep.sum()),
               report_fraction=keep.mean(), discordance_or_tie=wrong.sum()/keep.sum(),
               opposite_only=flipped.sum()/keep.sum())
    if location_boot is not None:
        groups = pd.DataFrame({"loc": pairs["loc"], "n": 1, "kept": keep, "wrong": wrong})
        stats = groups.groupby("loc")[["n", "kept", "wrong"]].sum().to_numpy()
        assert len(stats) == location_boot.shape[1]
        totals = stats[location_boot].sum(axis=1)
        cov = totals[:, 1] / totals[:, 0]
        acc = totals[:, 2] / np.where(totals[:, 1] == 0, np.nan, totals[:, 1])
        row.update(locations=len(stats), report_lo95=np.quantile(cov, 0.025),
                   report_hi95=np.quantile(cov, 0.975), discord_lo95=np.nanquantile(acc, 0.025),
                   discord_hi95=np.nanquantile(acc, 0.975))
    return row


def coverage_weights(score, wanted):
    """Weight the largest absolute score gaps for the requested reporting rate.

    Equal scores at the boundary get equal fractional weight. The resulting
    error is the expectation over uniform tie-breaking.
    """
    gap = np.abs(score)
    target = wanted * len(gap)
    pos = len(gap) - int(np.ceil(target))
    boundary = np.partition(gap, pos)[pos]
    if boundary == 0:
        return np.full(len(gap), np.nan)
    higher, tied = gap > boundary, gap == boundary
    return higher.astype(float) + tied * ((target - higher.sum()) / tied.sum())


def equal_coverage(pairs, method, wanted=0.90):
    num_wrong, denom = 0.0, 0.0
    for _, b in pairs.groupby("draw"):
        score = b[method].to_numpy()
        weights = coverage_weights(score, wanted)
        num_wrong += np.sum(weights * (score * b.truth.to_numpy() <= 0))
        denom += weights.sum()
    return num_wrong / denom


def contrast_samples(pairs, sample_group, rng):
    """Paired empirical intervals conditional on the observed 90% score cutoffs."""
    g1 = pairs["first"].map(sample_group).to_numpy()
    g2 = pairs["second"].map(sample_group).to_numpy()
    assert not pd.isna(g1).any() and not pd.isna(g2).any()
    groups, ids = np.unique(np.concatenate([g1, g2]), return_inverse=True)
    left, right = np.split(ids, 2)
    folds = np.full(len(groups), -1)
    fold_ids = pairs.fold.to_numpy()
    folds[left] = fold_ids
    folds[right] = fold_ids
    assert (folds[left] == fold_ids).all() and (folds[right] == fold_ids).all()
    codes = np.minimum(left, right) * len(groups) + np.maximum(left, right)
    edges, eid = np.unique(codes, return_inverse=True)
    sums = np.zeros((len(edges), 4))
    for _, idx in pairs.groupby("draw").indices.items():
        b = pairs.iloc[idx]
        for j, method in enumerate(["shallow", "spectrum_curve"]):
            score = b[method].to_numpy()
            w = coverage_weights(score, .90)
            sums[:, 2*j] += np.bincount(eid[idx], weights=w, minlength=len(edges))
            sums[:, 2*j+1] += np.bincount(eid[idx], weights=w * (score * b.truth.to_numpy() <= 0),
                                          minlength=len(edges))
    edge1, edge2 = np.divmod(edges, len(groups))
    within = edge1 == edge2
    out = []
    for _ in range(20):
        w = np.empty((200, len(groups)), dtype=int)
        for f in np.unique(folds):
            mask = folds == f
            k = mask.sum()
            w[:, mask] = rng.multinomial(k, np.full(k, 1/k), size=len(w))
        # Repeated visits and other within-group pairs travel with their group once.
        # Pairs across independent groups carry the product of group multiplicities.
        edge_weights = w[:, edge1] * w[:, edge2]
        edge_weights[:, within] = w[:, edge1[within]]
        out.append(edge_weights @ sums)
    b = np.vstack(out)
    samples = np.c_[b[:, 1]/b[:, 0], b[:, 3]/b[:, 2]]
    estimates = sums.sum(axis=0)
    point = np.array([estimates[1]/estimates[0], estimates[3]/estimates[2]])
    return groups, point, samples


def contrast_intervals(pairs, sample_group, rng):
    groups, point, samples = contrast_samples(pairs, sample_group, rng)
    names = ["shallow", "spectrum_curve", "spectrum_minus_shallow"]
    values = [*point, point[1]-point[0]]
    sims = [samples[:, 0], samples[:, 1], samples[:, 1]-samples[:, 0]]
    return [dict(quantity=name, value=v, low95=np.quantile(s, .025), high95=np.quantile(s, .975),
                 resampling_groups=len(groups)) for name, v, s in zip(names, values, sims)]


def matching_contrast(same, different, visits, countries):
    rows = []
    for label, units in [("reported coordinates", visits["loc"]), ("geographic groups", countries)]:
        # The two sets of pairs involve exactly the same samples and hence clusters.
        # Align every bootstrap draw across endpoints to preserve their dependence.
        ids_s, p_s, sim_s = contrast_samples(same, units, np.random.default_rng(61587))
        ids_d, p_d, sim_d = contrast_samples(different, units, np.random.default_rng(61587))
        assert np.array_equal(ids_s, ids_d) and same.fold.nunique() == different.fold.nunique() == 1
        delta = (p_s[1] - p_s[0]) - (p_d[1] - p_d[0])
        joint = (sim_s[:, 1]-sim_s[:, 0]) - (sim_d[:, 1]-sim_d[:, 0])
        rows.append(dict(resampling_unit=label, n_units=len(ids_s), same_pairs=len(same)//same.draw.nunique(),
                         between_pairs=len(different)//different.draw.nunique(),
                         same_curve_minus_raw=p_s[1]-p_s[0], between_curve_minus_raw=p_d[1]-p_d[0],
                         difference=delta, low95=np.quantile(joint,.025), high95=np.quantile(joint,.975)))
    return pd.DataFrame(rows)


def transfer_calibration(dev, rep, visits, initial):
    """Hold out whole geographic folds when using true runs to learn a margin."""
    from threadpoolctl import threadpool_limits
    from discovery_curves import DiscoveryCurve, FEATURES, make_challenges
    from run_benchmark import models

    meta = pd.read_csv(DATA / "samples.csv")
    with np.load(DATA / "anonymous_counts.npz") as packed:
        spectrum = make_challenges(meta, packed, repetitions=2)
    group_fold = dev[["group", "fold"]].drop_duplicates().set_index("group").fold
    assert group_fold.index.is_unique
    rawrep = pd.read_csv(DATA / "replicate_challenges.csv.gz")
    rawrep["fold"] = rawrep.group.map(group_fold).astype(int)
    assert set(rep["sample"]) == set(rawrep["sample"])
    pool = spectrum.loc[spectrum.cohort.eq("local_2022") &
                        ~spectrum["sample"].isin(rawrep["sample"])].copy()
    pool["fold"] = pool.group.map(group_fold).astype(int)
    rows = []
    for f in sorted(rawrep.fold.unique()):
        train = pool.loc[pool.fold.ne(f)]
        scored = rawrep.copy()
        valid = scored["fold"].eq(f)
        assert set(scored.loc[valid, "group"]).isdisjoint(train.group)
        assert set(scored["sample"]).isdisjoint(train["sample"])
        with threadpool_limits(limits=1):
            curve = DiscoveryCurve().fit(train)
            assert curve.status["converged"]
            scored[CURVE] = curve.predict(scored, extra=np.array([3.0]))[:, 0]
            huber = models()["Huber"].fit(train[FEATURES].to_numpy(), train.gain_8000)
            scored["Huber"] = huber.predict(scored[FEATURES].to_numpy())
        calib = pair_frame(scored.loc[~valid].assign(fold=0), "cross_run_gain", visits)
        tests = {
            "all 53": pair_frame(scored.loc[valid], "cross_run_gain", visits),
            "matched 46": pair_frame(scored.loc[valid & scored.same_run_gain.notna()],
                                     "cross_run_gain", visits),
        }
        for method in METHODS:
            m = threshold(calib, method)
            for cohort, test in tests.items():
                for source, cutoff in [("published count tables", initial[method]),
                                       ("other geographic groups actual runs", m)]:
                    row = rank_summary(test, method, cutoff, cohort)
                    row.update(fold=f, margin_source=source, wrong_count=int(
                        ((test[method].abs() >= cutoff) & (test[method] * test.truth <= 0)).sum()))
                    rows.append(row)
    detail = pd.DataFrame(rows)
    detail.to_csv(RESULTS / "technical_margin_folds.csv", index=False)
    by = ["population", "method", "margin_source"]
    pooled = detail.groupby(by, as_index=False).agg(
        samples=("samples", "sum"), distinct_pairs=("distinct_pairs", "sum"),
        pair_draws=("pair_draws", "sum"), reports=("reported_pair_draws", "sum"),
        wrong=("wrong_count", "sum"), min_margin=("margin", "min"), max_margin=("margin", "max"))
    pooled["report_fraction"] = pooled.reports / pooled.pair_draws
    pooled["discordance_or_tie"] = pooled.wrong / pooled.reports
    pooled.to_csv(RESULTS / "technical_margin_validation.csv", index=False)
    return pooled


def noise_audit(late, finite, visits):
    early = late.pivot(index="sample", columns="draw", values="richness").sort_index()
    gain = late.pivot(index="sample", columns="draw", values="gain_8000").reindex(early.index)
    assert early.notna().all().all() and gain.notna().all().all()
    shallow, deep = early.to_numpy(), (early + gain).to_numpy()
    i, j = np.triu_indices(len(early), 1)
    d0, d1 = shallow[i] - shallow[j], deep[i] - deep[j]
    e = finite.loc[early.index].to_numpy()
    de = e[i] - e[j]
    expected_cross = de[:, 0] * de[:, 1] < 0
    assert np.all(np.abs(de) > 1e-7), "Classify numerical expected ties explicitly"
    vm = visits.reindex(early.index)
    loc, day = vm["loc"].to_numpy(), vm["day"].to_numpy()
    repeat = (loc[i] == loc[j]) & (day[i] != day[j])
    rows = []
    for name, mask in [("all later", np.ones(len(i), dtype=bool)), ("repeat coordinates and dates", repeat)]:
        for selection in ["all", "observed 1-5", "expected >0-5"]:
            ok = (d0 != 0) & (d1 != 0) & mask[:, None]
            if selection == "observed 1-5":
                ok &= np.abs(d0) <= 5
            elif selection == "expected >0-5":
                ok &= np.abs(de[:, 0, None]) <= 5
            flips = (d0 * d1 < 0) & ok
            cross = expected_cross[:, None]
            # The same denominator for all three measurements removes endpoint tie differences.
            shallow_alt = deep_nested = eligible = 0
            for k in range(d0.shape[1]):
                for alt in range(d0.shape[1]):
                    if k == alt:
                        continue
                    common = ok[:, k] & (d0[:, alt] != 0)
                    eligible += common.sum()
                    deep_nested += (flips[:, k] & common).sum()
                    shallow_alt += ((d0[:, k] * d0[:, alt] < 0) & common).sum()
            rows.append(dict(population=name, selection=selection, pairs_in_scope=int(mask.sum()),
                             pair_draws=int(ok.sum()), observed_flip=flips.sum()/ok.sum(),
                             expected_cross_on_selected=(ok & cross).sum()/ok.sum(),
                             flipped_with_no_expected_cross=(flips & ~cross).sum()/flips.sum(),
                             common_eligible=int(eligible), shallow_to_deep_common=deep_nested/eligible,
                             shallow_to_shallow_common=shallow_alt/eligible))
    population = []
    for name, mask in [("all later", np.ones(len(i), dtype=bool)), ("repeat coordinates and dates", repeat)]:
        population.append(dict(population=name, distinct_pairs=mask.sum(),
                               expected_crossing_pairs=(expected_cross & mask).sum(),
                               expected_crossing_fraction=expected_cross[mask].mean()))
    return pd.DataFrame(rows), pd.DataFrame(population)


def main(cache):
    assert abs(expected_richness(np.array([2, 1, 1]), 2) - 11/6) < 1e-10
    predictions = pd.read_csv(RESULTS / "predictions.csv.gz")
    dev = predictions.loc[predictions.split.eq("country_OOF")]
    late = predictions.loc[predictions.split.eq("later_holdout")]
    all_reps = pd.read_csv(RESULTS / "replicate_predictions.csv.gz")
    reps = all_reps.dropna(subset=["same_run_gain"])
    visits = visit_metadata(cache)
    development = pair_frame(dev, "gain_8000", visits)
    cutoffs = {method: threshold(development, method) for method in METHODS}
    visits_late = pair_frame(late, "gain_8000", visits, visit_relation="same")
    revisit_samples = set(visits_late["first"]) | set(visits_late["second"])
    visit_controls = pair_frame(late.loc[late["sample"].isin(revisit_samples)],
                                "gain_8000", visits, visit_relation="different")
    nlocations = visits_late["loc"].nunique()
    boot = np.random.default_rng(37191).integers(nlocations, size=(4000, nlocations))
    datasets = {
        "development within fold": development,
        "later all": pair_frame(late, "gain_8000", visits),
        "later repeat coordinates different dates": visits_late,
        "revisit samples different coordinates and dates": visit_controls,
        "matched same run within fold": pair_frame(reps, "same_run_gain", visits),
        "matched cross run within fold": pair_frame(reps, "cross_run_gain", visits),
        "all technical cross run within fold": pair_frame(all_reps, "cross_run_gain", visits),
    }
    rows = []
    curve_rows = []
    uncertainty = []
    sample_group = pd.concat([predictions, all_reps])[["sample", "group"]].drop_duplicates().set_index("sample").group
    assert sample_group.index.is_unique
    rng = np.random.default_rng(212072)
    for name, pairs in datasets.items():
        for method, margin in cutoffs.items():
            row = rank_summary(pairs, method, margin, name, boot if pairs is visits_late else None)
            row["discordance_at_equal_90pct_coverage"] = equal_coverage(pairs, method)
            rows.append(row)
            if name in {"later all", "later repeat coordinates different dates",
                        "revisit samples different coordinates and dates",
                        "matched same run within fold", "matched cross run within fold"}:
                for pct in [55, 60, 65, 70, 75, 80, 85, 90, 95]:
                    err = row["discordance_at_equal_90pct_coverage"] if pct == 90 else equal_coverage(
                        pairs, method, pct / 100)
                    curve_rows.append(dict(population=name, method=method, reported_pct=pct,
                                           discordance_pct=100 * err))
        if name != "development within fold":
            units = visits["loc"] if pairs is visits_late else sample_group
            for item in contrast_intervals(pairs, units, rng):
                uncertainty.append(dict(population=name, **item))
    scores = pd.DataFrame(rows)
    scores.to_csv(RESULTS / "reportable_ranking.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(RESULTS / "rank_coverage_curves.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(RESULTS / "equal_coverage_intervals.csv", index=False)
    matching_contrast(visits_late, visit_controls, visits, sample_group).to_csv(
        RESULTS / "within_between_location_contrast.csv", index=False)
    noise, crossing = noise_audit(late, finite_profiles(set(late["sample"])), visits)
    noise.to_csv(RESULTS / "ranking_noise_controls.csv", index=False)
    crossing.to_csv(RESULTS / "expected_ranking_crossings.csv", index=False)
    calibrated = transfer_calibration(dev, all_reps, visits, cutoffs)
    print(scores[["population","method","margin","samples","distinct_pairs","report_fraction","discordance_or_tie"]].to_string(index=False))
    print(noise.round(4).to_string(index=False))
    print(crossing.round(4).to_string(index=False))
    print(calibrated.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "sewage_spectrum_cache")
    main(ap.parse_args().cache)
