"""
beta-PPI example

1. Extract ROI beta values from a beta-series image
2. Merge those values with a trial-wise moderator
3. Fit: target_ROI ~ source_ROI * moderator
"""

from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from nilearn.maskers import NiftiLabelsMasker

# example inputs
ATLAS_PATH = Path("/path/to/atlas.nii.gz") 
BETA_SERIES_PATH = Path("/path/to/sub-01_betaseries.nii.gz")
TRIAL_TABLE_PATH = Path("/path/to/sub-01_trials.csv")
MODERATOR_COL = "entropy"   #  trial-wise continuous variable, such as PE or task belief
OUTPUT_CSV = Path("/path/to/ppi_results.csv")


# Load atlas and trial table
atlas_img = nib.load(str(ATLAS_PATH))
atlas_data = atlas_img.get_fdata().astype(int)
roi_ids = sorted(i for i in np.unique(atlas_data) if i > 0)
roi_cols = [f"ROI_{i}" for i in roi_ids]
trial_df = pd.read_csv(TRIAL_TABLE_PATH).reset_index(drop=True)


# Extract ROI betas
masker = NiftiLabelsMasker(atlas_img, standardize=False)
beta_img = nib.load(BETA_SERIES_PATH)

# one 3D beta map per trial, in the same order as trial_df
beta_data = masker.fit_transform(beta_img)
beta_df = pd.DataFrame(beta_data, columns=roi_cols)
df = pd.concat([trial_df, beta_df], axis=1)


# Fit beta-PPI models
# target ~ source * moderator
results = []

for target in roi_cols:
    for source in roi_cols:
        if target == source:
            continue

        cols = [target, source, MODERATOR_COL]
        d = df[cols].dropna().copy()

        if len(d) < 10:
            continue

        # Mean-center variables 
        for c in cols:
            d[c] = d[c] - d[c].mean()

        formula = f"{target} ~ {source} * {MODERATOR_COL}"
        fit = smf.ols(formula, data=d).fit()

        results.append(
            {
                "TargetROI": target,
                "sourceROI": source,
                "sourceBeta": fit.params.get(source, np.nan),
                "sourceT": fit.tvalues.get(source, np.nan),
                "sourceP": fit.pvalues.get(source, np.nan),
                "InteractionBeta": fit.params.get(f"{source}:{MODERATOR_COL}", np.nan),
                "InteractionT": fit.tvalues.get(f"{source}:{MODERATOR_COL}", np.nan),
                "InteractionP": fit.pvalues.get(f"{source}:{MODERATOR_COL}", np.nan),
                "N": int(fit.nobs),
            }
        )

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_CSV, index=False)

