import os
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

dataset_dir = "datadirectory for inputs"
model_dir = "where the model outputs are saved"
sub_list = [ "List of subject IDS" ]
epochs = ("cue", "probe", "fb") #fb is feedback

# Design timing from out dataset
TR = 2.039
n_runs = 5
n_scans_per_run = 240
total_scans = n_runs * n_scans_per_run
run_len_sec = n_scans_per_run * TR
run_offsets = np.arange(n_runs) * run_len_sec
dur_cue = 1.0
dur_probe = 1.5
dur_fb = 0.5


SOURCE_EFFECT_TRUE = 0.14 #this is the median correlation between entropy and bold in the empirical data
B1_TRUE = 0.38 # this is the median from the observed B1
# Latent target interaction coefficient to sweep through.
INTERACTION_TRUE_GRID = np.linspace(0, 0.5, 21) #np.linspace(0, 0.8, 11)
# Shared BOLD SNR grid applied to both source and target.
bold_snr_grid = [0.1, 0.3, 0.5, 0.7, 0.9, 1, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5, 2.7, 2.9] #np.linspace(0.1, 3.0, 11)
n_reps = 100
N_JOBS_SIM = 40
prepared_subjects = []


# make autocorrelated noise, I already estiamted rho empricially to plug in later
def make_ar1_noise(n, rho):
    """Unit-variance AR(1) noise."""
    eps = np.random.normal(0.0, 1.0, size=n)
    x = np.zeros(n, dtype=float)
    x[0] = eps[0]
    innovation_sd = np.sqrt(max(1.0 - rho ** 2, 1e-12))
    for i in range(1, n):
        x[i] = rho * x[i - 1] + innovation_sd * eps[i]
    x = x - np.mean(x)
    x_sd = np.std(x)
    if x_sd < 1e-12:
        return np.zeros_like(x)
    return x / x_sd


def add_noise_to_match_snr(signal, snr, rho=0.0):
    """Scale noise so signal SD / noise SD is approximately snr."""
    signal = np.asarray(signal, dtype=float)
    sig_sd = np.std(signal) + 1e-12

    if rho == 0.0:
        noise = np.random.normal(0.0, 1.0, size=signal.shape)
        noise = noise - np.mean(noise)
        noise_sd = np.std(noise) + 1e-12
    else:
        noise = make_ar1_noise(signal.shape[0], rho=rho)
        noise_sd = np.std(noise) + 1e-12

    desired_noise_sd = sig_sd / max(snr, 1e-12)
    return signal + noise * (desired_noise_sd / noise_sd)


def ols_beta_t_p(y, X, idx):
    """Return beta, t, p for one coefficient in OLS."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)

    beta_hat, _, _, _ = linalg.lstsq(X, y)
    resid = y - X @ beta_hat
    df = X.shape[0] - np.linalg.matrix_rank(X)
    df = max(int(df), 1)
    sigma2 = float(np.sum(resid ** 2) / df)
    XtX_inv = linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 1e-20))
    tval = float(beta_hat[idx] / se[idx])
    pval = float(2.0 * stats.t.sf(np.abs(tval), df=df))
    return float(beta_hat[idx]), tval, pval

# get AFNI design matrices. You need AFNI in the shell env
def build_lss_matrices(sub, dd_dir, cue_stimtime, probe_stimtime, fb_stimtime):
    X_CUE = os.path.join(dd_dir, "X_cue_IM.xmat.1D")
    X_PROBE = os.path.join(dd_dir, "X_probe_IM.xmat.1D")
    X_FB = os.path.join(dd_dir, "X_fb_IM.xmat.1D")

    run_starts = np.arange(n_runs) * n_scans_per_run
    concat_arg = "1D:" + " ".join(str(int(v)) for v in run_starts)

    if not os.path.isfile(X_CUE):
        cmd = [
            "3dDeconvolve",
            "-nodata", str(total_scans), str(TR),
            "-concat", concat_arg,
            "-local_times",
            "-polort", str(1),
            "-num_stimts", "3",
            "-stim_times_IM", "1", cue_stimtime, "SPMG1", "-stim_label", "1", "cue",
            "-stim_times",    "2", probe_stimtime, "SPMG1", "-stim_label", "2", "probe",
            "-stim_times",    "3", fb_stimtime,    "SPMG1", "-stim_label", "3", "fb",
            "-x1D", X_CUE, "-x1D_stop",
        ]
        subprocess.run(cmd, check=True)

    if not os.path.isfile(X_PROBE):
        cmd = [
            "3dDeconvolve",
            "-nodata", str(total_scans), str(TR),
            "-concat", concat_arg,
            "-local_times",
            "-polort", str(1),
            "-num_stimts", "3",
            "-stim_times",    "1", cue_stimtime, "SPMG1", "-stim_label", "1", "cue",
            "-stim_times_IM", "2", probe_stimtime, "SPMG1", "-stim_label", "2", "probe",
            "-stim_times",    "3", fb_stimtime,    "SPMG1", "-stim_label", "3", "fb",
            "-x1D", X_PROBE, "-x1D_stop",
        ]
        subprocess.run(cmd, check=True)

    if not os.path.isfile(X_FB):
        cmd = [
            "3dDeconvolve",
            "-nodata", str(total_scans), str(TR),
            "-concat", concat_arg,
            "-local_times",
            "-polort", str(1),
            "-num_stimts", "3",
            "-stim_times",    "1", cue_stimtime, "SPMG1", "-stim_label", "1", "cue",
            "-stim_times",    "2", probe_stimtime, "SPMG1", "-stim_label", "2", "probe",
            "-stim_times_IM", "3", fb_stimtime,    "SPMG1", "-stim_label", "3", "fb",
            "-x1D", X_FB, "-x1D_stop",
        ]
        subprocess.run(cmd, check=True)

    LSS_CUE = os.path.join(dd_dir, "LSS_cue.1D")
    LSS_PROBE = os.path.join(dd_dir, "LSS_probe.1D")
    LSS_FB = os.path.join(dd_dir, "LSS_fb.1D")

    if not os.path.isfile(LSS_CUE):
        subprocess.run(["3dLSS", "-nodata", "-matrix", X_CUE, "-save1D", LSS_CUE], check=True)
    if not os.path.isfile(LSS_PROBE):
        subprocess.run(["3dLSS", "-nodata", "-matrix", X_PROBE, "-save1D", LSS_PROBE], check=True)
    if not os.path.isfile(LSS_FB):
        subprocess.run(["3dLSS", "-nodata", "-matrix", X_FB, "-save1D", LSS_FB], check=True)

    E_cue = np.loadtxt(LSS_CUE)
    E_probe = np.loadtxt(LSS_PROBE)
    E_fb = np.loadtxt(LSS_FB)

    return {"cue": E_cue, "probe": E_probe, "fb": E_fb}

# Subject preparation of design timing and model params
def prepare_subject(sub):
    cue_stimtime = os.path.join(dataset_dir, f"3dDeconvolve/sub-{sub}/cue_stimtime.1D")
    probe_stimtime = os.path.join(dataset_dir, f"3dDeconvolve/sub-{sub}/probe_stimtime.1D")
    fb_stimtime = os.path.join(dataset_dir, f"3dDeconvolve/sub-{sub}/fb_stimtime.1D")

    cue_onsets_mat = np.atleast_2d(np.loadtxt(cue_stimtime))
    probe_onsets_mat = np.atleast_2d(np.loadtxt(probe_stimtime))
    fb_onsets_mat = np.atleast_2d(np.loadtxt(fb_stimtime))

    cue_global = cue_onsets_mat + run_offsets[:, None]
    probe_global = probe_onsets_mat + run_offsets[:, None]
    fb_global = fb_onsets_mat + run_offsets[:, None]

    cue_times = cue_global.ravel()
    probe_times = probe_global.ravel()
    fb_times = fb_global.ravel()

    cue_times = cue_times[np.isfinite(cue_times) & (cue_times > 0)]
    probe_times = probe_times[np.isfinite(probe_times) & (probe_times > 0)]
    fb_times = fb_times[np.isfinite(fb_times) & (fb_times > 0)]

    stim_df = pd.concat([
        pd.DataFrame({"epoch": "cue", "onset": cue_times, "duration": dur_cue}),
        pd.DataFrame({"epoch": "probe", "onset": probe_times, "duration": dur_probe}),
        pd.DataFrame({"epoch": "fb", "onset": fb_times, "duration": dur_fb}),
    ], ignore_index=True).sort_values("onset", kind="mergesort").reset_index(drop=True)

    stim_df["run"] = np.floor(stim_df["onset"] / run_len_sec).astype(int)
    stim_df = stim_df.sort_values(["run", "onset"]).reset_index(drop=True)
    stim_df["trial_id"] = -1

    current_run = None
    trial_counter = -1
    for i in range(len(stim_df)):
        r = int(stim_df.loc[i, "run"])
        ep = str(stim_df.loc[i, "epoch"])
        if current_run is None or r != current_run:
            current_run = r
            trial_counter = -1
        if ep == "cue":
            trial_counter += 1
        stim_df.at[i, "trial_id"] = trial_counter

    # this is where we get the trial wise model params as the interaction term in PPI. Here for the simulation we use entropy
    edf = pd.read_csv(os.path.join(model_dir, f"sub-{sub}_dataframe_3dDeconvolve_pSpP.csv"))
    entropy_raw = np.asarray(edf["pSpP_entropy"].values, dtype=float)

    trial_pairs = np.array(list(zip(stim_df["run"].astype(int), stim_df["trial_id"].astype(int))))
    unique_pairs = np.unique(trial_pairs[trial_pairs[:, 1] >= 0], axis=0)

    n_map = min(len(unique_pairs), len(entropy_raw))
    entropy_z = zscore(entropy_raw[:n_map], ddof=0)
    mod_map = {tuple(k): v for k, v in zip(unique_pairs[:n_map], entropy_z)}

    trial_mod = np.full(len(stim_df), np.nan, dtype=float)
    for i in range(len(stim_df)):
        key = (int(stim_df.loc[i, "run"]), int(stim_df.loc[i, "trial_id"]))
        if key in mod_map:
            trial_mod[i] = mod_map[key]
    stim_df["trial_mod"] = trial_mod

    stim_df["amp"] = np.random.normal(1.0, 1.0, size=len(stim_df))

    stim_df["amp_z"] = stim_df.groupby("epoch")["amp"].transform( lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-12) )
    stim_df["mod_z"] = stim_df.groupby("epoch")["trial_mod"].transform( lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-12) )

    dd_dir = os.path.join(dataset_dir, f"3dDeconvolve/sub-{sub}")
    E = build_lss_matrices(sub, dd_dir, cue_stimtime, probe_stimtime, fb_stimtime)

    stim_df = stim_df.sort_values("onset").reset_index(drop=True)

    return {
        "sub": sub,
        "stim_df": stim_df,
        "onsets": stim_df["onset"].to_numpy(float),
        "durations": stim_df["duration"].to_numpy(float),
        "x": stim_df["amp_z"].to_numpy(float),
        "m": stim_df["mod_z"].to_numpy(float),
        "mods": {
            "cue": stim_df.loc[stim_df["epoch"].eq("cue"), "mod_z"].to_numpy(float),
            "probe": stim_df.loc[stim_df["epoch"].eq("probe"), "mod_z"].to_numpy(float),
            "fb": stim_df.loc[stim_df["epoch"].eq("fb"), "mod_z"].to_numpy(float),
        },
        "E": E,
        "frametimes": np.arange(total_scans) * TR,
    }

# Prepare all subjects with their timing
prepared_subjects = []
for sub in sub_list:
    prepared_subjects.append(prepare_subject(sub))

# this is to run simulation for each subject, based on its timing data and real model params
def simulate_subject(subj, interaction_true, bold_snr):
    """
    Simulate one subject and return subject-level beta-PPI results.
    """
    x = subj["x"]
    m = subj["m"]

    # Latent source signal
    source_noise = zscore(np.random.normal(0.0, 1.0, size=len(x)))
    source_latent = zscore( SOURCE_EFFECT_TRUE * x + np.sqrt(max(1.0 - SOURCE_EFFECT_TRUE ** 2, 0.0)) * source_noise )
    interaction_drive = zscore(source_latent * m)
    tgt_neural = B1_TRUE * source_latent + interaction_true * interaction_drive + zscore(m)

    # HRF-convolved BOLD signals.
    src_reg, _ = compute_regressor( exp_condition=(subj["onsets"], subj["durations"], source_latent), hrf_model="spm", frame_times=subj["frametimes"], )
    tgt_reg, _ = compute_regressor( exp_condition=(subj["onsets"], subj["durations"], tgt_neural), hrf_model="spm", frame_times=subj["frametimes"], )

    src_clean = src_reg[:, 0]
    tgt_clean = tgt_reg[:, 0]

    # Set BOLD SNR for source and target.
    y_src = add_noise_to_match_snr(src_clean, bold_snr, rho=0.17) #rho estimated from empircal noise residuals
    y_tgt = add_noise_to_match_snr(tgt_clean, bold_snr, rho=0.17)

    out = {}
    for ep in epochs:
        s = np.asarray(subj["E"][ep].T @ y_src, dtype=float).ravel()
        t_bold = np.asarray(subj["E"][ep].T @ y_tgt, dtype=float).ravel()
        m_ep = np.asarray(subj["mods"][ep], dtype=float).ravel()

        n = min(len(s), len(t_bold), len(m_ep))
        s = s[:n]
        t_bold = t_bold[:n]
        m_ep = m_ep[:n]

        # Standardize regressor, modulator, and interaction term.
        s_z = zscore(s)
        m_z = zscore(m_ep)
        int_z = zscore(s_z * m_z)
        t_z = zscore(t_bold)
        X = np.column_stack([s_z, m_z, int_z])

        if np.any(~np.isfinite(X)) or np.any(~np.isfinite(t_z)):
            out[ep] = {
                "beta_int": np.nan,
                "t_int": np.nan,
                "p_int": np.nan,
                "reject": np.nan,
            }
            continue

        try:
            beta_int, t_int, p_int = ols_beta_t_p(t_z, X, idx=2)
            reject = float(p_int < 0.05)
        except np.linalg.LinAlgError:
            beta_int = np.nan
            t_int = np.nan
            p_int = np.nan
            reject = np.nan

        out[ep] = {
            "beta_int": float(beta_int),
            "t_int": float(t_int),
            "p_int": float(p_int),
            "reject": float(reject),
        }

    return out

# one sim loop
def run_sim(interaction_true, bold_snr):
    subj_results = [
        simulate_subject(
            subj,
            interaction_true=interaction_true,
            bold_snr=bold_snr,
        )
        for subj in prepared_subjects
    ]

    results = {}
    for ep in epochs:
        beta_vals = np.array([r[ep]["beta_int"] for r in subj_results], dtype=float)
        p_vals = np.array([r[ep]["p_int"] for r in subj_results], dtype=float)
        reject_vals = np.array([r[ep]["reject"] for r in subj_results], dtype=float)

        valid_reject = reject_vals[np.isfinite(reject_vals)]
        valid_beta = beta_vals[np.isfinite(beta_vals)]
        valid_p = p_vals[np.isfinite(p_vals)]

        results[ep] = {
            "power": float(np.mean(valid_reject)) if len(valid_reject) else np.nan,
            "mean_p": float(np.mean(valid_p)) if len(valid_p) else np.nan,
            "mean_beta_int": float(np.mean(valid_beta)) if len(valid_beta) else np.nan,
            "sd_beta_int": float(np.std(valid_beta, ddof=1)) if len(valid_beta) > 1 else np.nan,
            "n_subjects": int(len(valid_reject)),
        }

    return results


def run_one_job(job):
    interaction_true, bold_snr, rep = job
    rep_summary = run_sim(interaction_true, bold_snr)
    return {
        "interaction_true": interaction_true,
        "bold_snr": bold_snr,
        "rep": rep,
        "summary": rep_summary,
    }

# test_out = simulate_subject(
#     prepared_subjects[0],
#     interaction_true=0.50,
#     bold_snr=1.50,
# )
# print(test_out["cue"])

# Simulation jobs
simulation_jobs = []
for i, interaction_true in enumerate(INTERACTION_TRUE_GRID):
    for j, bold_snr in enumerate(bold_snr_grid):
        for rep in range(n_reps):
            simulation_jobs.append((interaction_true, bold_snr, rep)) # will then pipe this throuhg "one job"

print(f"Running {len(simulation_jobs)} simulation jobs ...")
job_results = Parallel(n_jobs=N_JOBS_SIM, verbose=10)( delayed(run_one_job)(job) for job in simulation_jobs )

# Collect results
records = []
for jr in job_results:
    interaction_true = jr["interaction_true"]
    bold_snr = jr["bold_snr"]
    rep = jr["rep"]
    summary = jr["summary"]

    for ep in epochs:
        records.append({
            "epoch": ep,
            "interaction_true": interaction_true,
            "bold_snr": bold_snr,
            "rep": rep,
            "power": summary[ep]["power"],
            "mean_p": summary[ep]["mean_p"],
            "mean_beta_int": summary[ep]["mean_beta_int"],
            "sd_beta_int": summary[ep]["sd_beta_int"],
            "n_subjects": summary[ep]["n_subjects"],
            "alpha_group": 0.05,
            "source_effect_true": SOURCE_EFFECT_TRUE,
            "b1_true": B1_TRUE,
        })
results_df = pd.DataFrame(records)

# Aggregate 
power_df = (
    results_df
    .groupby(["epoch", "interaction_true", "bold_snr"], as_index=False)
    .agg(
        power=("power", "mean"),
        power_sd=("power", "std"),
        mean_p=("mean_p", "mean"),
        mean_beta_int=("mean_beta_int", "mean"),
        sd_beta_int=("sd_beta_int", "mean"),
        n_reps=("power", "count"),
    )
)

power_df.to_csv("somewhere", index=False)


# uncomment to plot power figs
# for ep in epochs:
#     mat = power_df[power_df["epoch"] == ep].pivot(
#         index="interaction_true",
#         columns="bold_snr",
#         values="power"
#     ).sort_index(axis=0).sort_index(axis=1)

#     plt.figure(figsize=(7, 6))
#     im = plt.imshow(mat.values, origin="lower", aspect="auto", interpolation="nearest")
#     plt.colorbar(im, label="Power")
#     plt.xticks(np.arange(len(mat.columns)), [f"{x:.2f}" for x in mat.columns], rotation=45)
#     plt.yticks(np.arange(len(mat.index)), [f"{x:.2f}" for x in mat.index])
#     plt.xlabel("Shared BOLD SNR")
#     plt.ylabel("Target standardized interaction effect")
#     plt.title(f"Individual-subject beta-PPI power map for {ep}")
#     plt.tight_layout()

#     fig_path = os.path.join(out_dir, f"beta_ppi_interaction_power_map_{ep}.png")
#     plt.savefig(fig_path, dpi=200)
#     plt.show()
#     print("Saved figure:", fig_path)