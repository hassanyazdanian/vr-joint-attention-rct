# VR joint attention trial · Third revision

This folder contains the additional post hoc analyses and descriptive counts for trial IRCT20221224056907N1. It adds no participant-level records. All paths in the commands below start at the repository root.

## Where to find each result

| Manuscript location | File under `r3/` | Source and scope |
| --- | --- | --- |
| Table 2 | `aggregates/table2_school_counts.csv` | Randomized counts by masked school and arm. Intervention is training, and control is sham. Intervention is training, and control is sham. |
| Table 3 | `aggregates/table3_safety.csv` | Numbers of forms reporting each item and available forms, by arm. |
| Section 3.1 | `aggregates/session_counts.csv` | Scheduled sessions, instructor forms, second activities and documented headset activities. |
| Table 8 | `aggregates/table8_jast.csv` | First-attempt successes and assessed children for each task, visit and arm. |
| Table S2.4 A–B | `results/contrasts_32.csv` | Main, unadjusted-for-verbal-status and permutation results for both visits. |
| Table S2.4 C | `results/omnibus_16.csv` | Overall interaction tests and available count-model tests. |
| Table S2.4 D | `results/alternative_fits_18.csv` | Exploratory count and ordinal estimates with diagnostic flags. |
| Table S2.4 E | `results/school_contrasts.csv` | 32 contrasts each for the main model, school fixed effects and school-by-visit models. The estimates without verbal status are in `contrasts_32.csv`. |

For main outcomes in Tables 5–7, 9 and 10, see [the primary reproduction script](../scripts/reproduce_primary.py) and [the trial codebook](../docs/CODEBOOK.md). The earlier release is [version 1.0.1](https://doi.org/10.5281/zenodo.22313203). Use this folder for the expanded sensitivity analysis.

## Run with the public repository

Use a separate Python 3.12 environment for these scripts. The package versions in this folder are independent of the original primary analysis environment.

```bash
python -m venv ../vrja-env-r3
source ../vrja-env-r3/bin/activate
python -m pip install -r r3/requirements.txt
python r3/scripts/reproduce_sensitivity.py . /tmp/vrja-r3-results --check
python r3/scripts/jast_first_attempt.py
```

The example uses a Unix shell. Choose a new or empty output directory for each run. The sensitivity script reads the two public longitudinal CSV files in `data/` and pre-existing model outputs in `results/`. It recalculates the permutation tests and Holm adjustments. It reads the mixed-model estimates, count and ordinal fits from archived CSVs. The `--check` option compares the three generated files with the corresponding R3 outputs.

### Permutation analysis

For each of 16 outcomes, treatment labels are shuffled 100,000 times among children with available scores within each verbal-status stratum. Each child’s visits stay together. The original blocks of four could not be reconstructed. The covariance estimates are fixed from a model with visit and verbal status and no treatment terms. The test model includes treatment, visit, their interaction and verbal status. Seed 20260825 and the outcome name determine each random stream.

The two visit-specific tests use absolute studentized contrasts. The overall test uses the upper tail of the two-degree-of-freedom Wald statistic divided by two. Each permutation p-value is (exceedances + 1) / 100,001. Holm adjustment covers both visits together, separately for 20 primary and 12 secondary contrasts within each method. The 16 omnibus p-values are unadjusted.

In the contrast file, `adj_` and `unadj_` indicate models with and without verbal status. The `perm_` columns report the permutation analysis. The suffixes `p`, `holm` and `mcse` denote the raw p-value, Holm-adjusted p-value and Monte Carlo standard error of the raw permutation p-value. Confidence intervals are pointwise. For JAST ARJA, the primary and permutation Holm-adjusted p-values round to .019 and .067 at T2 and .012 and .023 at T3.

## Analyses requiring additional inputs

The commands below are for researchers with authorized access to the necessary inputs. Keep those files outside the repository. No participant-to-school mapping, original workbook, individual JAST records or completed session forms are included here.

**School adjustment.** The stored contrasts come from the trial’s school sensitivity analysis. The public script uses the same model-fitting code with a separate input reader. Supply an authorized CSV with `id`, `time`, `group`, `verbal`, the 16 modeled outcomes in the public data schema and a `school` column coded A through D. Use a unique study code for each child and all three visit rows, leaving unavailable scores blank. The script compares the set of outcome profiles with the public data and writes aggregate results only. The public ID order contains no school information.

```bash
python r3/scripts/school_models.py /private/authorized_long.csv /tmp/vrja-school
```

**JAST.** The public command displays the 36 cells transcribed from Table 8. With an authorized file it independently tabulates first-attempt success as a score of 3 among observed scores of 0–3 and checks the results against all 36 cells. The CSV requires `id,group,time,task,score` with one row per child, visit and task. Use 0 for sham, 1 for training, T1 through T3 for visits and 1 through 6 for tasks. Leave unobserved scores empty or omit their rows. A failed task has score 0.

```bash
python r3/scripts/jast_first_attempt.py --scores /private/authorized_task_scores.csv
```

**Session summaries.** Table 3 and Section 3.1 counts come from the manuscript. A child could contribute several forms. The safety denominators count available forms. The child totals exclude 10 tutorial forms. A missing instructor form does not establish a missed session. Session counts cover the 15 scheduled sessions per randomized child. Headset tolerance was assessed at screening. Both groups received two tutorials before the scheduled sessions.
