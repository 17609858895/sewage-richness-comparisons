"""Validate discovery counts across separately recorded sequencing runs of a specimen."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from discovery_curves import (
    DEPTH,
    FEATURES,
    DiscoveryCurve,
    analytical,
    make_challenges,
    shallow_features,
)
from prepare_counts import (
    COUNT_NAME,
    COUNT_URL,
    DATA,
    LOCAL_XLSX,
    META_URL,
    RESULTS,
    retrieve,
    token,
)
from run_benchmark import PROPOSED, models, scores


FILENAME = "panres_counts.csv"
URL = "https://zenodo.org/api/records/14652833/files/panres_counts.csv/content"
DRAWS = 12


def build(path, cache, meta):
    raw = retrieve(cache, FILENAME, URL, "md5", "bebc5b09e6c0bcd2c15994299b49a1ab")
    catalog_file = retrieve(
        cache,
        "gs3_reference_metadata.xlsx",
        META_URL.replace("MOESM4", "MOESM5"),
        "sha256",
        "7c1275bd15665b8fe1815dafb8082c81fb40daafedd4bad2fffac6bbbd7429e8",
    )
    # A fixed author-supplied reference catalogue, independent of the test samples.
    # The unrestricted run file contains additional clusters outside the study's reporting universe.
    catalog = set(
        pd.read_excel(catalog_file, usecols=["cluster_representative_98"]).cluster_representative_98
    )
    o = pd.read_excel(LOCAL_XLSX, keep_default_na=False).query("isolation_source=='wastewater'")
    replicated = o.loc[o.duplicated("unique_sample_id", keep=False)].set_index("ena_run_acc")
    cols = ["genepid", "sample_name", "cluster_representative_98", "fragmentCountAln"]
    small = [
        c.loc[c.sample_name.isin(replicated.index) & c.cluster_representative_98.isin(catalog)]
        for c in pd.read_csv(raw, usecols=cols, chunksize=125000)
    ]
    a = pd.concat(small, ignore_index=True)
    assert a.genepid.notna().all() and a.fragmentCountAln.gt(0).all()
    assert np.array_equal(
        a.fragmentCountAln.to_numpy(), a.fragmentCountAln.astype(np.int64).to_numpy()
    )
    run_map = (
        a[["genepid", "sample_name"]]
        .drop_duplicates()
        .join(replicated[["unique_sample_id", "library_id", "batch_name"]], on="sample_name")
    )
    assert run_map.groupby("genepid").unique_sample_id.nunique().eq(1).all()
    assert run_map.groupby("unique_sample_id").genepid.nunique().eq(1).all()
    assert not run_map.duplicated(["genepid", "library_id"]).any()
    cluster_file = retrieve(cache, COUNT_NAME, COUNT_URL, "md5", "0b8d35daf47d261073a2c39b1835485e")
    labeled = pd.read_csv(
        cluster_file, usecols=["genepid", "cluster_representative_98", "fragmentCountAln"]
    )
    labeled = labeled.loc[labeled.genepid.isin(run_map.genepid)].set_index(
        ["genepid", "cluster_representative_98"]
    )
    rows = []
    pooled_matches = 0
    equal_depth_totals = 0
    vector_matches = 0
    packed = np.load(DATA / "anonymous_counts.npz")
    off = packed["offsets"]
    values = packed["counts"]
    index = meta.reset_index().set_index("sample")
    for gid, part in a.groupby("genepid"):
        key = token("s", int(gid))
        info = index.loc[key]
        i = int(info["index"])
        assert info.cohort == "local_2022"
        # Anonymous columns need within-specimen identity only to evaluate overlap.
        # Different reference entries can belong to the same 98% cluster.
        table = part.pivot_table(
            index="sample_name",
            columns="cluster_representative_98",
            values="fragmentCountAln",
            aggfunc="sum",
            fill_value=0,
        ).sort_index()
        mat = table.to_numpy(dtype=np.int64)
        sizes = mat.sum(axis=1)
        pooled = np.sort(mat.sum(axis=0))
        ref = values[off[i] : off[i + 1]]
        per_cluster = labeled.loc[int(gid), "fragmentCountAln"].sort_index()
        pooled_labeled = table.sum(axis=0).sort_index()
        if per_cluster.index.equals(pooled_labeled.index) and np.array_equal(
            per_cluster, pooled_labeled
        ):
            vector_matches += 1
        if np.array_equal(pooled, ref):
            pooled_matches += 1
        if pooled.sum() == ref.sum():
            equal_depth_totals += 1
        idx = np.arange(len(mat))
        pairs = [
            (j, k) for j in idx for k in idx if j != k and sizes[j] >= DEPTH and sizes[k] >= 6000
        ]
        paired = [(j, k) for j, k in pairs if sizes[j] >= 8000]
        # Pair sampling is uniform over eligible ordered pairs. Equal draws keep biological weights equal.
        options = paired or pairs
        for d in range(DRAWS if options else 0):
            rng = np.random.default_rng([61441, int(key[1:9], 16), d])
            j, k = options[rng.integers(len(options))]
            pilot = rng.multivariate_hypergeometric(mat[j], DEPTH)
            other = rng.multivariate_hypergeometric(mat[k], 6000)
            within = np.nan
            if paired:
                extra = rng.multivariate_hypergeometric(mat[j] - pilot, 6000)
                within = int(np.sum((pilot == 0) & (extra > 0)))
            cross = int(np.sum((pilot == 0) & (other > 0)))
            ie, gt, mix = analytical(pilot, np.array([3.0]))
            rows.append(
                {
                    "sample": key,
                    "group": info["group"],
                    "year": info["year"],
                    "draw": d,
                    "n_runs": len(mat),
                    "same_run_gain": within,
                    "cross_run_gain": cross,
                    "iNEXT q0": ie[0],
                    "Smoothed Good–Toulmin": gt[0],
                    "Within-sample Poisson mixture": mix[0],
                    **shallow_features(pilot),
                }
            )
    if min(pooled_matches, vector_matches) != run_map.genepid.nunique():
        raise ValueError(
            "The per-run catalogue does not reconstruct every published biological-sample count spectrum."
        )
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, float_format="%.13g", compression="gzip")
    audit = {
        "linked_runs": len(run_map),
        "linked_samples": run_map.genepid.nunique(),
        "matching_reconstructed_pooled_spectra": pooled_matches,
        "matching_labeled_cluster_vectors": vector_matches,
        "matching_pooled_total": equal_depth_totals,
        "cross_run_samples": df["sample"].nunique(),
        "paired_control_samples": df.dropna(subset=["same_run_gain"])["sample"].nunique(),
        "runs_by_campaign": run_map.batch_name.value_counts().to_dict(),
        "draws_per_sample": DRAWS,
        "reference_clusters": len(catalog),
        "source": URL,
        "md5": "bebc5b09e6c0bcd2c15994299b49a1ab",
    }
    (RESULTS / "replicate_audit.json").write_text(
        json.dumps(audit, indent=2, default=int), encoding="utf-8"
    )
    return df


def main(cache, rebuild):
    meta = pd.read_csv(DATA / "samples.csv")
    path = DATA / "replicate_challenges.csv.gz"
    rep = build(path, cache, meta) if rebuild or not path.exists() else pd.read_csv(path)
    # The saved, rounded shallow-only features are the reproducible entry point.
    rep = pd.read_csv(path)
    with np.load(DATA / "anonymous_counts.npz") as pack:
        development = make_challenges(meta, pack)
    development = development.loc[development.cohort.eq("local_2022")].reset_index(drop=True)
    rep["fold"] = -1
    for fold, (aa, bb) in enumerate(
        GroupKFold(5).split(development, groups=development.group), start=1
    ):
        train = development.iloc[aa].query("draw < 2")
        test = rep.group.isin(development.group.iloc[bb].unique())
        assert set(rep.loc[test, "sample"]).isdisjoint(train["sample"]) and set(
            rep.loc[test, "group"]
        ).isdisjoint(train.group)
        if not test.any():
            continue
        curve = DiscoveryCurve().fit(train)
        rep.loc[test, PROPOSED] = curve.predict(rep.loc[test], np.array([3.0]))[:, 0]
        huber = models()["Huber"].fit(train[FEATURES].to_numpy(), train.gain_8000)
        rep.loc[test, "Huber"] = huber.predict(rep.loc[test, FEATURES].to_numpy())
        rep.loc[test, "fold"] = fold
    assert rep.fold.between(1, 5).all() and rep[PROPOSED].notna().all()
    methods = [
        PROPOSED,
        "Huber",
        "iNEXT q0",
        "Smoothed Good–Toulmin",
        "Within-sample Poisson mixture",
    ]
    report = []
    for condition in ["same_run", "cross_run", "cross_run_paired"]:
        use = rep.dropna(subset=["same_run_gain"]) if condition != "cross_run" else rep
        target = "same_run_gain" if condition == "same_run" else "cross_run_gain"
        for name in methods:
            report.append(
                {
                    "condition": condition,
                    "model": name,
                    "samples": use["sample"].nunique(),
                    "groups": use.group.nunique(),
                    "mean_gain": use[target].mean(),
                    **scores(use[target].to_numpy(), use[name].to_numpy()),
                }
            )
    pd.DataFrame(report).to_csv(RESULTS / "replicate_metrics.csv", index=False)
    keep = [
        "sample",
        "group",
        "year",
        "draw",
        "n_runs",
        "fold",
        "richness",
        "same_run_gain",
        "cross_run_gain",
    ] + methods
    rep[keep].to_csv(RESULTS / "replicate_predictions.csv.gz", index=False, float_format="%.9g")
    paired = rep.dropna(subset=["same_run_gain"]).copy()
    paired["gain_difference"] = paired.cross_run_gain - paired.same_run_gain
    paired["error_difference"] = (paired[PROPOSED] - paired.cross_run_gain).abs() - (
        paired[PROPOSED] - paired.same_run_gain
    ).abs()
    paired["improvement_over_huber"] = (paired.Huber - paired.cross_run_gain).abs() - (
        paired[PROPOSED] - paired.cross_run_gain
    ).abs()
    terms = ["gain_difference", "error_difference", "improvement_over_huber"]
    by_group = paired.groupby("group")[terms].sum()
    denom = paired.groupby("group").size().to_numpy()
    rng = np.random.default_rng(90509)
    draw = rng.integers(len(by_group), size=(4000, len(by_group)))
    sampled = by_group.to_numpy()[draw].sum(axis=1) / denom[draw].sum(axis=1)[:, None]
    ci = np.quantile(sampled, [0.025, 0.975], axis=0)
    pd.DataFrame(
        {
            "contrast": terms,
            "mean": paired[terms].mean().to_numpy(),
            "low95": ci[0],
            "high95": ci[1],
        }
    ).to_csv(RESULTS / "replicate_paired.csv", index=False)
    print(pd.DataFrame(report).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", "~")).expanduser() / "sewage_spectrum_cache",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.cache, args.rebuild)
