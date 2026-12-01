# Lifetime nonfatal overdose — statistical analysis

Analysis code accompanying **Sedative-Pill Misuse and Duration of Regular Substance Use Are Associated with Lifetime Nonfatal Overdose**.

## Run

Python 3.13.5. Install dependencies with `pip install -r requirements.txt`.

```bash
python overdose_analysis.py <local-input.csv> --output analysis_results
```

The notebook contains the same analysis functions and prompts for local paths. The default is 1,000 full-cross-validation bootstrap resamples; a smaller `--bootstrap` value is for testing only.

## Input

Supply a locally merged CSV, one row per participant retained after parent-study quality control (before analytic exclusions). Preserve the source merge order, original numeric coding, and duration blanks. Do not include names or original participant identifiers. Column names below are standardized aliases, not source database field names. The script generates a temporary row key internally. Keep the original data and any local mapping private.

| Field | Definition / coding |
|---|---|
| `overdose_count` | Lifetime nonfatal drug-overdose count, including intentional overdose |
| `age_years` | Age at baseline, years |
| `marital_status` | 1 married; 2 divorced; 3 single |
| `education_level` | 0 below high school diploma; 1 diploma or higher |
| `employment_status` | 0 unemployed; 1 employed |
| `treatment_group` | 1 residential; 2 opioid agonist maintenance treatment; 3 Congress 60 |
| `years_heroin`, `years_other_opioids`, `years_nonprescribed_methadone` | Regular-use duration in years; other-opioid item includes opium and other opioids such as tramadol, with the longest duration recorded within the combined item |
| `years_stimulants`, `years_cannabis`, `years_alcohol` | Regular-use duration in years; stimulant item denotes amphetamine/methamphetamine |
| `years_sedatives` | Regular-use duration in years for sedative pills without prescription |
| `years_cocaine`, `years_hallucinogens` | Regular-use duration in years; descriptive only |
| `asi_psychiatric`, `asi_employment`, `asi_legal`, `asi_family` | ASI-5 domain composite scores, 0–1 |
| `route_code` | 1 oral; 2 intranasal; 3 smoking; 4 non-IV injection; 5 IV injection; 0 or blank missing |
| `abstinence_months` | Longest lifetime abstinence period, months |
| `cluster_id` | Anonymous numeric treatment-center cluster code |

The original study-specific sample construction and duration coding are retained: missing overdose counts are excluded; incomplete primary duration histories without observed positive use are excluded; blank primary duration entries in the retained histories are coded as zero under the original recording convention; participants without regular use of any of the four selected non-sedative classes are excluded. This rule reproduces the original study analysis and is not a general missing-data recommendation. The input must preserve the original blanks to reproduce selection summaries. Exact cross-validation reproduction requires the original row order and software environment.

## Scope and outputs

This package preserves the reported analyses implemented in the supplied statistical reanalysis script, including descriptive summaries, logistic regressions, sensitivity and interaction models, cluster-robust inference, Holm adjustment, cross-validation, bootstrap intervals and calibration statistics. Calibration decile summaries are numerical only. Figure rendering, unpublished alternative models and center-level counts are omitted. No data are included. Other analyses reported in the article but not implemented in the supplied reanalysis script are outside this package's scope.

Data access is subject to ethical and institutional approval.
