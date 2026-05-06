Code accompanying the manuscript:
**“Frontoparietal Hub Connectivity Integrates Information from Multiple Sources”**

## Overview

This repository provides analysis code for examining how trial wise variables modulate functional connectivity from a behavioral model. The core methodological contribution is a **beta-series psychophysiological interaction (beta-PPI)** framework that quantifies **trial-by-trial modulation of functional connectivity** by model-derived variables.

The repository includes:

* An implementation of beta-PPI, see beta_ppi.py
* A simulation framework to validate the method, see simulation.py
* A group-level Network-Based Statistics (NBS) pipeline for inference on connectivity patterns, see ppi_nbs.py

---

## Data Availability

The dataset used in the manuscript is publicly available on OpenNeuro:

**Dataset:**
[https://openneuro.org/datasets/ds006821](https://openneuro.org/datasets/ds006821)

**DOI:**
doi:10.18112/openneuro.ds006821.v1.0.0

Please note this dataset was prevoiusly published in Leach, S. C., Hollow, H., Jiang, J., & Hwang, K. (2025). Frontoparietal Hubs Leverage Probabilistic Representations and Integrated Uncertainty to Guide Cognitive Flexibility. Journal of Neuroscience, 45(49).

## Software and Dependencies

All analyses were performed using python, with the following tools.

* **Python (≥ 3.8)**
  Main environment for simulation, beta-PPI modeling, and group-level statistics.

* **AFNI**
  Used for design matrix construction for simulation (e.g. `3dLSS`).
  [https://afni.nimh.nih.gov/](https://afni.nimh.nih.gov/)

* **GLMsingle**
  Used for single-trial (beta-series) estimation of fMRI responses.
  [https://github.com/cvnlab/GLMsingle](https://github.com/cvnlab/GLMsingle)

---

### Python Packages

The following Python packages are required:

* **numpy** 
* **scipy** 
* **pandas** 
* **nibabel** 
* **nilearn**
* **statsmodels** – regression modeling 
* **joblib** for parallel computing



