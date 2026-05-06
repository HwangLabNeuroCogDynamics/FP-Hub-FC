"""
beta-PPI 

This script demonstrates the beta-series PPI (beta-PPI) analysis:

1. Extract trial-wise ROI beta values from a beta-series image. In our study, this is output from GLMsingle
2. Combine these values with a trial-wise moderator (e.g., entropy in our study)
3. Fit regression models of the form:
       target_ROI ~ source_ROI * moderator

The interaction term (source × moderator) reflects connectivity
modulation by the trial-wise variable.
"""

from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from nilearn.maskers import NiftiLabelsMasker


############ 
# User-defined inputs
###########
ATLAS_PATH = Path("/path/to/atlas.nii.gz") # in our study, we use schaeffer ROIs.
BETA_SERIES_PATH = Path("/path/to/sub-01_betaseries.nii.gz") # this is output from GLMsingle, where single trial beta estimates are saved in each Volumne.
TRIAL_TABLE_PATH = Path("/path/to/sub-01_trials.csv") #a trial wise variable of interest
# Column in the trial table containing the moderator (e.g., entropy,  task belief)
MODERATOR_COL = "entropy"
OUTPUT_CSV = Path("/path/to/ppi_results.csv")


############ 
# Load data
###########
# Load atlas (defines ROI labels)
atlas_img = nib.load(str(ATLAS_PATH))
atlas_data = atlas_img.get_fdata().astype(int)

# Get ROI indices 
roi_ids = sorted(i for i in np.unique(atlas_data) if i > 0)
roi_cols = [f"ROI_{i}" for i in roi_ids]

# Load trial-wise table (must align with beta-series order)
trial_df = pd.read_csv(TRIAL_TABLE_PATH).reset_index(drop=True)


############ 
# Extract ROI beta values
###########
# Masker extracts mean signal per ROI for each trial
masker = NiftiLabelsMasker(atlas_img, standardize=False)
# Beta-series image: one 3D volume per trial
beta_img = nib.load(BETA_SERIES_PATH)
# Output shape: (n_trials, n_rois)
beta_data = masker.fit_transform(beta_img)
beta_df = pd.DataFrame(beta_data, columns=roi_cols)
# Combine trial variables and ROI betas
df = pd.concat([trial_df, beta_df], axis=1)


############ 
# Fit beta-PPI models
###########
results = []

# Loop over all ROI pairs
for target in roi_cols:
    for source in roi_cols:
        if target == source:
            continue  # skip self-connections

        # Select relevant columns
        cols = [target, source, MODERATOR_COL]
        d = df[cols].dropna().copy()

        # Require sufficient trials
        if len(d) < 10:
            continue

        # Mean-center variables
        for c in cols:
            d[c] = d[c] - d[c].mean()

        # Fit regression: target ~ source * moderator. Note that here both source and moderator will have its own coef as in R formula
        formula = f"{target} ~ {source} * {MODERATOR_COL}"
        fit = smf.ols(formula, data=d).fit()

        # Store results
        results.append(
            {
                "TargetROI": target,
                "sourceROI": source,

                # Main effect of source (baseline connectivity)
                "sourceBeta": fit.params.get(source, np.nan),
                "sourceT": fit.tvalues.get(source, np.nan),
                "sourceP": fit.pvalues.get(source, np.nan),

                # Interaction term (connectivity modulation)
                "InteractionBeta": fit.params.get(f"{source}:{MODERATOR_COL}", np.nan),
                "InteractionT": fit.tvalues.get(f"{source}:{MODERATOR_COL}", np.nan),
                "InteractionP": fit.pvalues.get(f"{source}:{MODERATOR_COL}", np.nan),

                "N": int(fit.nobs),
            }
        )


#Save results
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_CSV, index=False)