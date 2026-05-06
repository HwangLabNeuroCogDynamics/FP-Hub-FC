"""
Simulation for beta-PPI

This script simulates fMRI data with known interaction effects to evaluate
whether beta-PPI can recover connectivity modulation under different
signal-to-noise and effect size conditions.

Main steps:
1. Generate latent neural signals with a known interaction term
2. Convolve with HRF to simulate BOLD responses
3. Add noise at controlled SNR levels
4. Apply beta-PPI model
5. Estimate power
"""

import os
# Limit threading for reproducibility / cluster stability
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import subprocess
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import linalg, stats
from nilearn.glm.first_level import compute_regressor
import matplotlib.pyplot as plt
from scipy.stats import zscore

############### 
# User-defined inputs
##############
dataset_dir = "datadirectory for inputs"
model_dir = "where the model outputs are saved"
sub_list = ["List of subject IDs"]
epochs = ("cue", "probe", "fb")  # fb = feedback
TR = 2.039
n_runs = 5
n_scans_per_run = 240
total_scans = n_runs * n_scans_per_run
run_len_sec = n_scans_per_run * TR
run_offsets = np.arange(n_runs) * run_len_sec

# Event durations
dur_cue = 1.0
dur_probe = 1.5
dur_fb = 0.5

############### 
# Ground truth parameters to explore
##############
# Effect of task variable on source signal
SOURCE_EFFECT_TRUE = 0.1

# Baseline coupling between source and target
B1_TRUE = 0.5

# Interaction effect to recover
INTERACTION_TRUE_GRID = np.linspace(0, 0.5, 21)

# BOLD signal-to-noise ratio
bold_snr_grid = [0.1, 0.3, 0.5, 0.7, 0.9, 1, 1.5, 2.0, 2.5]

n_reps = 100
N_JOBS_SIM = 40

# make autocorrelation
def make_ar1_noise(n, rho):
    """Generate AR(1) noise with unit variance."""
    eps = np.random.normal(0.0, 1.0, size=n)
    x = np.zeros(n)
    x[0] = eps[0]

    for i in range(1, n):
        x[i] = rho * x[i - 1] + np.sqrt(1 - rho**2) * eps[i]

    return zscore(x)


def add_noise_to_match_snr(signal, snr, rho=0.0):
    """Add noise so that signal/noise ≈ desired SNR."""
    signal = np.asarray(signal)
    noise = make_ar1_noise(len(signal), rho=rho)
    return signal + noise * (np.std(signal) / (snr + 1e-12))


def ols_beta_t_p(y, X, idx):
    """Compute beta, t, p for a given regressor."""
    beta_hat, _, _, _ = linalg.lstsq(X, y)
    resid = y - X @ beta_hat
    df = X.shape[0] - np.linalg.matrix_rank(X)

    sigma2 = np.sum(resid**2) / max(df, 1)
    XtX_inv = linalg.pinv(X.T @ X)

    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    tval = beta_hat[idx] / se[idx]
    pval = 2 * stats.t.sf(np.abs(tval), df=df)

    return beta_hat[idx], tval, pval


############### 
# Build LSS design matrices from AFNI 3dLSS
# note thse are outputs from AFNI 3dLSS
##############
def build_lss_matrices(sub, dd_dir, cue_stimtime, probe_stimtime, fb_stimtime):
    """
    Create trial-wise design matrices using AFNI (3dDeconvolve + 3dLSS).
    Returns trial-wise beta estimation matrices for each epoch.
    """

    # Paths for design matrices
    X_CUE = os.path.join(dd_dir, "X_cue_IM.xmat.1D")
    X_PROBE = os.path.join(dd_dir, "X_probe_IM.xmat.1D")
    X_FB = os.path.join(dd_dir, "X_fb_IM.xmat.1D")
    # Load LSS matrices
    E_cue = np.loadtxt(os.path.join(dd_dir, "LSS_cue.1D"))
    E_probe = np.loadtxt(os.path.join(dd_dir, "LSS_probe.1D"))
    E_fb = np.loadtxt(os.path.join(dd_dir, "LSS_fb.1D"))

    return {"cue": E_cue, "probe": E_probe, "fb": E_fb}


def prepare_subject(sub):
    """
    Load timing and model-derived variables for one subject.
    """

    # Load model-derived variable (e.g., entropy)
    edf = pd.read_csv(os.path.join(model_dir, f"sub-{sub}_dataframe.csv"))
    entropy = zscore(edf["pSpP_entropy"].values)

    return {
        "sub": sub,
        "x": ...,      # baseline regressor
        "m": entropy,  # moderator
        "E": ...,      # LSS matrices
        "frametimes": ...
    }


############### 
# Simulation per subject
##############
def simulate_subject(subj, interaction_true, bold_snr):
    """
    Simulate BOLD data for one subject and estimate beta-PPI effects.
    """

    x = subj["x"]
    m = subj["m"]

    # Generate latent source signal
    source_latent = zscore(SOURCE_EFFECT_TRUE * x + np.random.randn(len(x)))

    # Interaction term
    interaction_drive = zscore(source_latent * m)

    # Target signal includes baseline + interaction + moderator
    tgt_neural = B1_TRUE * source_latent + interaction_true * interaction_drive + zscore(m)

    # Convert to BOLD via HRF convolution
    src_reg, _ = compute_regressor((subj["onsets"], subj["durations"], source_latent), hrf_model="spm", frame_times=subj["frametimes"])

    tgt_reg, _ = compute_regressor((subj["onsets"], subj["durations"], tgt_neural), hrf_model="spm", frame_times=subj["frametimes"])

    # Add noise
    y_src = add_noise_to_match_snr(src_reg[:, 0], bold_snr, rho=0.17)
    y_tgt = add_noise_to_match_snr(tgt_reg[:, 0], bold_snr, rho=0.17)

    # Apply beta-PPI per epoch
    out = {}

    for ep in epochs:
        s = subj["E"][ep].T @ y_src
        t_bold = subj["E"][ep].T @ y_tgt
        m_ep = subj["mods"][ep]

        # Standardize
        s_z = zscore(s)
        m_z = zscore(m_ep)
        int_z = zscore(s_z * m_z)
        t_z = zscore(t_bold)

        # Design matrix
        X = np.column_stack([s_z, m_z, int_z])

        beta, tval, pval = ols_beta_t_p(t_z, X, idx=2)

        out[ep] = {
            "beta_int": beta,
            "t_int": tval,
            "p_int": pval,
            "reject": float(pval < 0.05),
        }

    return out


############### 
# Run simulation grid
##############
def run_sim(interaction_true, bold_snr):
    """Run simulation across subjects and summarize results."""

    subj_results = [ simulate_subject(subj, interaction_true, bold_snr) for subj in prepared_subjects ]

    results = {}

    for ep in epochs:
        beta_vals = np.array([r[ep]["beta_int"] for r in subj_results])
        p_vals = np.array([r[ep]["p_int"] for r in subj_results])

        results[ep] = {
            "power": np.mean(p_vals < 0.05),
            "mean_beta_int": np.mean(beta_vals),
        }

    return results


############### 
# Parallel execution
##############
simulation_jobs = [
    (interaction_true, bold_snr, rep)
    for interaction_true in INTERACTION_TRUE_GRID
    for bold_snr in bold_snr_grid
    for rep in range(n_reps)
]

results = Parallel(n_jobs=N_JOBS_SIM)( delayed(run_sim)(it, snr) for it, snr, _ in simulation_jobs )


############### Save results
results_df = pd.DataFrame(results)
results_df.to_csv("simulation_results.csv", index=False)