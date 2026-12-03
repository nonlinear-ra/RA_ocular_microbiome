"""Load clinical metadata and genus relative-abundance profiles from APRAC inputs."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .rds_reader import read_metadata_rds
else:
    from rds_reader import read_metadata_rds


METAFILE = "1.sample.info.original.rds"
GENUSFILE = "2-1a.tax_6Genus0.001_RA.txt"
CLINICAL_FIELDS = {
    "Age": "age",
    "BMI": "bmi",
    "Gender": "sex",
    "Smoking (0=no, 1=current, 2=previous)": "smoking",
}


def _genus_percentages(path, patient_ids):
    with path.open(encoding="utf-8") as stream:
        samples = next(csv.reader(stream, delimiter="\t"))[1:]
    if not samples or len(samples) != len(set(samples)) or not all(samples):
        raise ValueError("Missing or duplicated sample column in the genus table")
    table = pd.read_csv(path, sep="\t", index_col=0)
    if table.index.has_duplicates or table.index.hasnans:
        raise ValueError("Missing or duplicated genus label")
    if len(patient_ids.difference(table.columns)):
        raise ValueError("At least one complete RA patient lacks a genus profile")
    abundance = table.loc[:, patient_ids].T.apply(pd.to_numeric, errors="raise").astype(float)
    values = abundance.to_numpy()
    if np.isinf(values).any() or (values < 0).any() or (values > 100).any():
        raise ValueError("Expected raw genus percentages in [0, 100] or NaN")
    abundance.columns = ["genus__" + genus for genus in abundance.columns]
    return abundance


def load_cohort(data_dir):
    """Return clinical covariates, genus percentages, and binary ocular outcomes for complete RA cases.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing `1.sample.info.original.rds` and `2-1a.tax_6Genus0.001_RA.txt`.
    """
    root = Path(data_dir)
    metadata = read_metadata_rds(root / METAFILE)
    if metadata.SampleID.isna().any() or metadata.SampleID.duplicated().any():
        raise ValueError("Missing or duplicated sample identifier in the metadata")
    metadata = metadata.set_index("SampleID")
    group = pd.to_numeric(metadata["Group (1=HC,2=RA)"], errors="raise")
    ra = metadata.loc[group.eq(2)]
    outcome = pd.to_numeric(ra["Oculopathy（0=no, 1=yes）"], errors="raise")
    if not outcome.dropna().isin([0, 1]).all():
        raise ValueError("Expected ocular status coded as 0, 1 or missing")
    clinical = (ra.loc[outcome.notna(), list(CLINICAL_FIELDS)]
                .rename(columns=CLINICAL_FIELDS).apply(pd.to_numeric, errors="raise"))
    if (not clinical.sex.dropna().isin([1, 2]).all()
            or not clinical.smoking.dropna().isin([0, 1, 2]).all()
            or np.isinf(clinical.to_numpy(dtype=float)).any()):
        raise ValueError("Unexpected clinical coding in source metadata")
    clinical = clinical.dropna()
    y = outcome.loc[clinical.index].astype(int).rename("ocular_record")
    abundance = _genus_percentages(root / GENUSFILE, clinical.index)
    return clinical.join(abundance), y
