"""
Group-level Network-Based Statistics (NBS) for FC matrices.
Input:
    interaction_beta.npy
        Numpy array with shape (n_subjects, ROIA, ROIB)
        ROIA and B do not have to be squared matrix as in our paper.

Output:
    Significant connectivity components after permutation-based NBS.
"""

import os
# Limit threading for reproducibility and better parallel performance
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from joblib import Parallel, delayed


############### 
# inputs
##############
DATA_PATH = "interaction_beta.npy"
OUT_DIR = "./nbs_interaction"
os.makedirs(OUT_DIR, exist_ok=True)
# One-sample t-test threshold for edge selection
T_THRESH = 2.026
# Number of permutations for NBS
N_PERM = 1000
# Parallel jobs
N_JOBS = 36
# Random seed for permutation reproducibility
RNG_SEED = 100


############### 
# Load subject-level interaction betas
##############
# X has shape: subjects x nodes_A x nodes_B
X = np.load(DATA_PATH)
S, Nt, Ns = X.shape


############### 
# Mask edges with too few valid subjects
##############
edge_n = np.sum(np.isfinite(X), axis=0)
bad_edges = edge_n < 20

if np.any(bad_edges):
    X = X.copy()
    X[:, bad_edges] = np.nan
    print(f"Masked {int(np.sum(bad_edges))} edges with < 20 valid subjects")


############### 
# Permutation
##############
def one_perm_max_strength(seed_u32, X, T_THRESH):
    """
    Compute the maximum component strength under one sign-flip permutation.
    """

    np.random.seed(int(seed_u32))

    # Sign-flip across subjects for a one-sample null
    signs = np.random.choice([-1.0, 1.0], size=(X.shape[0], 1, 1))
    Xp = X * signs

    # Edgewise t-test
    Tp, _ = stats.ttest_1samp(Xp, popmean=0.0, axis=0, nan_policy="omit")
    supr_p = np.abs(Tp) > T_THRESH

    Nt, Ns = supr_p.shape
    ij = np.argwhere(supr_p)

    if ij.size == 0:
        return 0.0

    # Build adjacency matrix across the two node sets
    adj_bi = np.zeros((Nt + Ns, Nt + Ns), dtype=bool)
    ti = ij[:, 0]
    sj = ij[:, 1] + Nt
    adj_bi[ti, sj] = True
    adj_bi[sj, ti] = True
    Ap = csr_matrix(adj_bi.astype(np.uint8))
    ncp, labp = connected_components(Ap, directed=False, return_labels=True)

    # Compute maximum suprathreshold component strength
    max_stat = 0.0
    for c in range(ncp):
        nodes = np.where(labp == c)[0]
        t_nodes = nodes[nodes < Nt]
        s_nodes = nodes[nodes >= Nt] - Nt
        if t_nodes.size == 0 or s_nodes.size == 0:
            continue
        supr_sub = supr_p[np.ix_(t_nodes, s_nodes)]
        if not np.any(supr_sub):
            continue

        T_sub = Tp[np.ix_(t_nodes, s_nodes)]
        cstat = float(np.sum(np.abs(T_sub[supr_sub])))
        if cstat > max_stat:
            max_stat = cstat

    return max_stat


############### 
# Observed test statistics
##############
# One-sample t-test across subjects
T_obs, P_obs = stats.ttest_1samp(X, popmean=0.0, axis=0, nan_policy="omit")
supr = np.abs(T_obs) > T_THRESH

print(f"Suprathreshold edges: {int(np.sum(supr))}")


############### 
# Find observed components
##############
components_edges = []
components_stat = []

ij = np.argwhere(supr)

if ij.size > 0:
    adj_bi = np.zeros((Nt + Ns, Nt + Ns), dtype=bool)
    ti = ij[:, 0]
    sj = ij[:, 1] + Nt
    adj_bi[ti, sj] = True
    adj_bi[sj, ti] = True

    A = csr_matrix(adj_bi.astype(np.uint8))
    n_comp, labels = connected_components(A, directed=False, return_labels=True)
else:
    n_comp = 0
    labels = np.zeros(Nt + Ns, dtype=int)
for c in range(n_comp):
    nodes = np.where(labels == c)[0]
    t_nodes = nodes[nodes < Nt]
    s_nodes = nodes[nodes >= Nt] - Nt

    if t_nodes.size == 0 or s_nodes.size == 0:
        continue
    supr_sub = supr[np.ix_(t_nodes, s_nodes)]
    if not np.any(supr_sub):
        continue

    T_sub = T_obs[np.ix_(t_nodes, s_nodes)]
    cstat = float(np.sum(np.abs(T_sub[supr_sub])))
    ij_sub = np.argwhere(supr_sub)
    edges = np.column_stack([t_nodes[ij_sub[:, 0]], s_nodes[ij_sub[:, 1]]]).astype(int)

    components_edges.append(edges)
    components_stat.append(cstat)

components_stat = np.asarray(components_stat, dtype=np.float64)

print(f"Observed components: {components_stat.size}")
if components_stat.size > 0:
    print(f"Max observed component stat: {components_stat.max():.3f}")


############### 
# get null distribution from permutation
##############
np.random.seed(RNG_SEED)
perm_seeds = np.random.randint(0, 2**32 - 1, size=N_PERM, dtype=np.uint32)

null_max = Parallel(n_jobs=N_JOBS, backend="loky", verbose=10)( delayed(one_perm_max_strength)(s, X, T_THRESH) for s in perm_seeds )
null_max = np.asarray(null_max, dtype=np.float64)

print(f"Null max 95th percentile: {np.percentile(null_max, 95):.3f}")


############### 
# Component-level p values
##############
comp_p = np.ones_like(components_stat, dtype=np.float64)

for k, cs in enumerate(components_stat):
    comp_p[k] = (1.0 + np.sum(null_max >= cs)) / (1.0 + null_max.size)

sig_comp_idx = np.where(comp_p <= 0.05)[0]
print(f"Significant components (p <= 0.05): {sig_comp_idx.size}")


############### 
# Significant edges
##############
sig_edges = np.zeros((Nt, Ns), dtype=bool)

for k in sig_comp_idx:
    e = components_edges[k]
    sig_edges[e[:, 0], e[:, 1]] = True

print(f"Significant edges: {int(np.sum(sig_edges))}")


# Save outputs

prefix = os.path.join(OUT_DIR, "NBS")
mean_beta = np.nanmean(X, axis=0)
np.save(prefix + "__mean_beta.npy", mean_beta)
np.save(prefix + "__t.npy", T_obs)
np.save(prefix + "__p_unc.npy", P_obs)
np.save(prefix + "__supr.npy", supr)
np.save(prefix + "__null_max.npy", null_max)
np.save(prefix + "__comp_stat.npy", components_stat)
np.save(prefix + "__comp_p.npy", comp_p)
np.save(prefix + "__sig_edges.npy", sig_edges)