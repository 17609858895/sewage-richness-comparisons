"""Link the 2022 workbook to the 2025 release and save anonymous abundance spectra.

Run this script from any working directory. Pass --cache to reuse downloaded files.
Only anonymous cluster multiplicities enter the model. Sorting is independent per sample.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests


HERE = Path(__file__).resolve().parent
LOCAL_XLSX = Path(os.environ.get("MUNK_METADATA", str(HERE / "source" / "41467_2022_34312_MOESM3_ESM.xlsx")))
DATA = HERE / "data"
RESULTS = HERE / "results"
META_NAME = "gs3_sample_metadata.xlsx"
COUNT_NAME = "counts_clusters.csv"
META_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-66070-7/"
    "MediaObjects/41467_2025_66070_MOESM4_ESM.xlsx"
)
COUNT_URL = "https://zenodo.org/api/records/14652833/files/counts_clusters.csv/content"


def digest(path, algorithm):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def retrieve(cache, name, url, algorithm, checksum):
    path = cache / name
    if path.exists() and digest(path, algorithm) == checksum:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cache / (name + ".downloading")
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for block in response.iter_content(1024 * 1024):
                handle.write(block)
    if digest(tmp, algorithm) != checksum:
        raise ValueError("Checksum mismatch for " + name)
    tmp.replace(path)
    return path


def token(prefix, value):
    return prefix + hashlib.sha256((prefix + str(value)).encode()).hexdigest()[:16]


def main(cache):
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    meta_file = retrieve(
        cache,
        META_NAME,
        META_URL,
        "sha256",
        "2d7627aa46718f87c3ba5b49c2a46293256f843a1346bfca3be57b7f66f79489",
    )
    count_file = retrieve(cache, COUNT_NAME, COUNT_URL, "md5", "0b8d35daf47d261073a2c39b1835485e")
    original = pd.read_excel(LOCAL_XLSX, sheet_name="Supplementary Data 1", keep_default_na=False)
    sewage = original.loc[original.isolation_source.eq("wastewater")].copy()
    new = pd.read_excel(meta_file, sheet_name="SD1 Sample metadata", keep_default_na=False)
    new = new.loc[new.isolation_source.eq("wastewater")].copy()
    runs = new.loc[
        new.ena_run_acc.str.fullmatch(r"ERR\d+"), ["ena_run_acc", "genepid"]
    ].drop_duplicates()
    assert runs.ena_run_acc.is_unique and sewage.ena_run_acc.is_unique
    linked = sewage[["ena_run_acc", "unique_sample_id"]].merge(runs, validate="one_to_one")
    crosswalk = linked[["unique_sample_id", "genepid"]].drop_duplicates()
    assert crosswalk.unique_sample_id.is_unique and crosswalk.genepid.is_unique
    assert new.groupby("genepid")[["country", "year"]].nunique().max().max() == 1
    groups = new.drop_duplicates("genepid").set_index("genepid")
    # One source spells Côte d'Ivoire twice. Some Greenland records switch between
    # Denmark and Greenland across releases. Group them in one block for validation.
    validation_group = groups.country.replace(
        {"C√¥te d'Ivoire": "Cote d'Ivoire", "Greenland": "Denmark"}
    )
    columns = ["genepid", "cluster_representative_98", "fragmentCountAln"]
    counts = pd.read_csv(count_file, usecols=columns)
    assert not counts.duplicated(columns[:2]).any()
    assert (
        pd.api.types.is_integer_dtype(counts.fragmentCountAln)
        and counts.fragmentCountAln.gt(0).all()
    )
    assert counts.genepid.isin(groups.index).all()
    linked_ids = set(crosswalk.genepid)
    samples = []
    spectra = []
    for gid, part in counts.groupby("genepid", sort=True):
        meta = groups.loc[gid]
        cohort = (
            "local_2022"
            if gid in linked_ids
            else ("later_2020_21" if meta.year >= 2020 else "other_2018_19")
        )
        x = np.sort(part.fragmentCountAln.to_numpy(dtype=np.int32))
        samples.append(
            {
                "sample": token("s", gid),
                "group": token("g", validation_group.loc[gid]),
                "year": int(meta.year),
                "cohort": cohort,
                "assigned": int(x.sum()),
                "clusters": len(x),
            }
        )
        spectra.append(x)
    samples = pd.DataFrame(samples)
    assert samples["sample"].is_unique
    samples.to_csv(DATA / "samples.csv", index=False)
    np.savez_compressed(
        DATA / "anonymous_counts.npz",
        counts=np.concatenate(spectra),
        offsets=np.cumsum([0] + [len(x) for x in spectra]),
    )
    eligible = samples.loc[samples.assigned >= 8000]
    by_cohort = (
        eligible.groupby("cohort")
        .agg(samples=("sample", "size"), geographic_blocks=("group", "nunique"))
        .to_dict("index")
    )
    stats = {
        "local_workbook_sha256": digest(LOCAL_XLSX, "sha256"),
        "workbook_rows": len(original),
        "workbook_distinct_samples": original.unique_sample_id.nunique(),
        "wastewater_runs": len(sewage),
        "negative_control_runs": int(original.isolation_source.eq("Negative control").sum()),
        "wastewater_samples": sewage.unique_sample_id.nunique(),
        "wastewater_countries": sewage.country_alpha3.nunique(),
        "wastewater_city_strings": sewage.city.nunique(),
        "wastewater_country_city_pairs": len(sewage[["country", "city"]].drop_duplicates()),
        "wastewater_coordinate_pairs": len(sewage[["latitude", "longtitude"]].drop_duplicates()),
        "local_multi_run_samples": int(sewage.groupby("unique_sample_id").size().gt(1).sum()),
        "matched_local_runs": len(linked),
        "matched_local_samples": len(crosswalk),
        "gs3_metadata_samples": len(groups),
        "gs3_counts_samples": len(samples),
        "matched_local_samples_with_counts": int(samples.cohort.eq("local_2022").sum()),
        "eligible_at_8000": by_cohort,
        "source": {"processed_counts": COUNT_URL, "metadata": META_URL},
    }
    (RESULTS / "input_audit.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, default=int), encoding="utf-8"
    )
    flow = samples.groupby(["cohort", "year"]).agg(
        with_counts=("sample", "size"),
        at_8000=("assigned", lambda x: x.ge(8000).sum()),
        at_16000=("assigned", lambda x: x.ge(16000).sum()),
    )
    flow.to_csv(RESULTS / "sample_flow.csv")
    print(json.dumps(stats, ensure_ascii=False, default=int), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", "~")).expanduser() / "sewage_spectrum_cache",
    )
    main(args.parse_args().cache)
