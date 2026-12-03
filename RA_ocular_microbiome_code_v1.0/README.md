# Gut Microbiota and Recorded Ocular Involvement in Rheumatoid Arthritis — Analysis Functions (v1.0)

This repository provides the modular Python functions used for data loading, genus-level compositional preprocessing, multivariable feature selection, predictive model training and hyperparameter optimization, and TreeSHAP model interpretation.

## Data Sources

This study analyzes publicly available clinical metadata and 16S rRNA genus relative-abundance profiles from the Asia Pacific Rheumatoid Arthritis Cohort (APRAC; Li et al., *Scientific Data* 12, 232, 2025, doi:10.1038/s41597-025-04422-0):

- `1.sample.info.original.rds` (clinical metadata, available via the APRAC GitHub repository: https://github.com/xGroup5/1000RA)
- `2-1a.tax_6Genus0.001_RA.txt` (genus-level relative-abundance matrix, available via Figshare doi:10.6084/m9.figshare.27603876.v2 and GitHub)

## Package Contents

- `rds_reader.py` — Parser for reading the APRAC `.rds` clinical metadata file into a pandas DataFrame.
- `cohort.py` — `load_cohort(data_dir)` builds the complete-case RA clinical and genus relative-abundance tables with binary recorded ocular outcomes.
- `ocular_model_methods.py` — Core analytical functions:
  - `clr_percent`: Centered log-ratio (CLR) transformation with uniform pseudocount adjustment (default 0.005 percentage points).
  - `clinical_design`, `scaled_design`: Clinical covariate encoding and training-fold standardization.
  - `screen_genera`: Multivariable logistic regression screening across all 106 CLR-transformed genera parameterized via 105 orthonormal Helmert contrasts, returning Wald estimates, *P*-values, and Benjamini–Hochberg *q*-values.
  - `tree_grid`, `fit_model`, `select_and_predict`, `performance`: Logistic regression and XGBoost model fitting, discovery-set cross-validated hyperparameter search, threshold selection (maximizing sensitivity subject to FPR <= 0.30), and evaluation metrics (AUROC, non-interpolated average precision, Brier score, sensitivity, specificity, PPV, accuracy).
  - `crossfit_shap`, `plot_explanations`, `plot_roc`, `run_methods`: Repeated cross-validated TreeSHAP attribution/interaction estimation and visualization functions.
- `requirements.txt` — Python package versions used during analysis (Python 3.10.15).

## Installation

```bash
python -m pip install -r requirements.txt
```
