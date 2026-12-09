# Predicting Prolonged Hospital Length of Stay Using ICU Patient Data

**Author:** Ruiyang Hu  
**Course:** BIOSTAT 707 Final Project  
**Project type:** Individual project; Project #1, Prolonged Length of Stay

## Project overview

This project aims to predict prolonged hospitalization using information recorded during the first 48 hours of ICU admission. The primary outcome is hospital length of stay >14 days among patients who survived hospitalization. A sensitivity analysis will examine in-hospital death or length of stay >14 days among all eligible stays. Exactly 14 days will be classified as a negative outcome.

The recorded length of stay measures time from ICU admission to the end of hospitalization, including time after ICU discharge. It does not represent ICU duration, time before ICU admission, or remaining days after the 48-hour prediction point. The study design is described in [707-proposal.md](707-proposal.md).

## Current status

Preparation and modeling are complete in `notebooks/02_data_preparation.ipynb` and `notebooks/03_modeling_and_evaluation.ipynb`. The timing review excludes RecordID 138477 (recorded LOS = 1 day), in addition to 60 missing-LOS records. Current prepared cohorts contain 3,385 survivors (1,025 events) and 3,939 eligible stays (1,579 composite events), with 41 predictors. Proposal counts precede this timing exclusion.

The fixed stratified test sets contain 677 primary stays (205 events) and 788 sensitivity stays (316 events). Baseline logistic, ridge logistic, and random forest results are in `reports/modeling/`; figures are in `figures/modeling/`. Section 8 of Notebook 03 adds bootstrap uncertainty using the existing held-out probabilities without retraining.

## Final report

The [final report notebook](final_report.ipynb) is the editable source. The [HTML report](output/final_report.html) is an offline export; download it and open it in a browser to read the formatted report.

After editing the notebook, regenerate the HTML before committing or uploading:

```sh
pixi run --locked final-report-html
```

This command exports the notebook's saved outputs without rerunning the analysis. Commit and push both `final_report.ipynb` and `output/final_report.html` so readers see the same report in either format.

## Data source and license

The project uses only **Set A** of the [PhysioNet/Computing in Cardiology Challenge 2012, version 1.0.0](https://physionet.org/content/challenge-2012/1.0.0/). The source describes adult ICU stays lasting at least 48 hours, admission descriptors, first-48-hour clinical measurements, and separate hospital outcomes.

The original source files are [set-a.zip](https://physionet.org/files/challenge-2012/1.0.0/set-a.zip) and [Outcomes-a.txt](https://physionet.org/files/challenge-2012/1.0.0/Outcomes-a.txt). The dataset is publicly accessible under the **Open Data Commons Attribution License v1.0 (ODC-BY)**, as stated on the dataset page. Data use requires attribution. This dataset license does not establish a license for project code.

Raw data are stored locally under `data/raw/`, which is excluded from version control except for its directory placeholder. Raw data should not be committed.

### Citations

The provider requests the Challenge citation:

Silva I, Moody G, Scott DJ, Celi LA, Mark RG. Predicting in-hospital mortality of patients in ICU: The PhysioNet/Computing in Cardiology Challenge 2012. *Computing in Cardiology*. 2012;39:245-248. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC3965265/).

The dataset page also requests the PhysioNet platform citation:

Pollard T, et al. PhysioNet as a global platform for biomedical research. *Nature Health*. 2026;1:792-795. [DOI](https://doi.org/10.1038/s44360-026-00096-z).

## Project structure

| Path | Purpose |
| --- | --- |
| `707-proposal.md` | Research question, cohort definitions, and planned analysis |
| `notebooks/01_data_exploration.ipynb` | Data loading, identifier checks, outcome summaries, and exploratory plotting code |
| `src/download_data.py` | Standalone download and extraction script |
| `data/raw/` | Local source archives, outcomes, and extracted patient files |
| `figures/` | Exported exploration and modeling figures |
| `reports/` | Saved analysis tables, including `modeling/` test and bootstrap results |
| `pixi.toml` | Environment definition and dependencies |
| `pixi.lock` | Locked dependency resolution |
| `.gitignore` | Exclusions for raw data, environments, and temporary files |

Data exploration and subsequent modeling will remain in notebooks. The download script performs no analysis.

## Pixi environment setup

The manifest and lockfile support **Windows x86-64 (`win-64`), Linux x86-64 (`linux-64`), and Apple Silicon macOS (`osx-arm64`)**, using Python 3.12 and the existing dependency constraints. Intel macOS is not configured. From the project root, with Pixi installed, run these commands in PowerShell or a Unix shell:

```sh
pixi install --locked
pixi run --locked python src/download_data.py
pixi run --locked jupyter lab
```

Installation requires network access unless packages are cached. The downloader reuses existing local source downloads. Run notebooks 01, 02, and 03 in order for a full reproduction; this includes model training. Select the Pixi environment kernel. In VS Code the interpreter is `.pixi/envs/default/python.exe` on Windows and `.pixi/envs/default/bin/python` on Linux/macOS. Notebook root discovery works from the project root or `notebooks/`.

To reproduce **only the bootstrap**, open Notebook 03 and run the single code cell in **section 8** directly, skipping earlier training cells. Existing `data/processed/{primary,sensitivity}_analysis.csv` and `reports/modeling/{test_predictions,test_metrics,split_manifest}.csv` are required. The cell checks cohort size, exclusion of 138477, test membership/outcomes, and agreement with original metrics (absolute tolerance 1e-12). It does not change existing predictions, metrics, or figures.

Outputs are `reports/modeling/bootstrap_test_metrics.csv` and `reports/modeling/bootstrap_model_differences.csv`, also displayed as readable tables in the notebook. For each endpoint, 2,000 outcome-stratified resamples use seed 707 (restarted separately) and preserve positive/negative counts. All models share sample indices within each replicate; paired differences use those same replicates. The 95% CIs are percentile intervals. AUROC differences are A minus B; Brier improvements are B minus A, so positive values favor A.

These intervals quantify test-set sampling uncertainty conditional on the fitted models, fixed split, and outcome counts. They exclude variability from model development and external validation. Comparisons are descriptive without multiplicity adjustment; intervals alone do not establish definitive superiority.

### Verification and platform limits

Dependency resolution succeeded for all three platforms using `pixi lock`. Existing Windows package URLs, versions, builds, and hashes were preserved; Pixi only added a missing license metadata field to one shared package record. No manifest dependency constraints were changed. `pixi install --locked` succeeded on Windows, and the bootstrap cell executed successfully using the existing Windows Pixi interpreter. Original input files, saved results, and figures were checked for unchanged content.

Linux/macOS environments were **resolved only**: neither installation nor execution was tested on those systems. The complete analysis was not rerun during this update because doing so would retrain the models. Windows verification covers environment installation, numerical-library imports, and the requested bootstrap execution, not a new full-analysis run.

The Windows DLL setup in Notebook 03 runs only under `os.name == "nt"`, derives paths from `sys.prefix`, and retains DLL handles for the kernel lifetime. Linux/macOS skip it. No machine-specific absolute paths are needed.

Sandboxed Pixi commands in this editing session failed with a home-directory discovery error; the same commands succeeded outside the sandbox. If that issue occurs and the environment already exists, launch Jupyter directly on Windows:

```powershell
.\.pixi\envs\default\python.exe -m jupyterlab
```

On Linux/macOS the corresponding interpreter path is `.pixi/envs/default/bin/python`; this fallback has not been tested there. After dependency changes, update both manifest and lockfile with `pixi lock`; use `pixi install --locked` for reproduction without changing the lock.

## Academic attribution and AI assistance

AI tools, including ChatGPT and Codex, were used to assist with environment configuration, debugging, and troubleshooting technical issues. The project proposal, including the research question, study design, and planned analytical methods, was written independently by the author.



