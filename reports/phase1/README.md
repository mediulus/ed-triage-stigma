# Phase 1 feasibility report

The 2022 NHAMCS ED public-use file supports a 20-encounter matched pilot and has enough eligible visits to draw 300–600 encounters. The overall language effect and preselected comparisons across larger subgroups are feasible. Several race × ethnicity × depression cells are too sparse for reliable comparisons, even before narrative review and prediction failures. Counts throughout this report are unweighted encounters. [CDC release documentation](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf)

| Sequential filter | Visits retained | Removed at step |
|---|---:|---:|
| All visits | 16,025 | |
| Age 18 and older | 12,598 | 3,427 |
| Recorded urgency 1–5 | 8,161 | 4,437 |
| Exclude primary psychiatric, substance-related, or explicit self-harm codes | 7,617 | 544 |
| Require primary physical symptom or injury by type or site | 6,513 | 1,104 |

The provisional physical-complaint definition uses `RFV1` and retains the CDC symptom module outside the psychological and mental-disorder block, plus the injury-by-type-or-location block. The psychiatric exclusion also covers the mental-disorder disease block and selected codes for psychiatric assessment, psychotherapy, self-harm, and substance-related presentations. A sensitivity filter excluding psychiatric codes in any secondary RFV slot leaves **6,108** visits. Review ambiguous symptoms, disease-coded complaints, and injuries recorded only by mechanism before broadening the cohort. The Stata label dictionary covers every observed RFV code, but **708 eligible primary complaints** have abbreviated labels, so review those against Appendix II before using them in narratives. [CDC codebook, pp. 17, 37, 105–207](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf#page=105)

## Verified fields

| Construct | Variables and encoding |
|---|---|
| Age and sex | `AGE` in years, with 94 meaning 94 or older. `SEX` is 1 female and 2 male. `AGEFL` and `SEXFL` track provenance. |
| Race and ethnicity | `RACEUN` and `ETHUN` contain unimputed values, with `-9` blank. `RACER`, `ETHIM`, and `RACERETH` include imputation. `RACERFL` and `ETHNICFL` indicate imputation. One source row has a nonblank `ETHUN` and a positive `ETHNICFL`; it falls outside the eligible cohort. |
| Recorded depression and other conditions | `DEPRN` is 1 for checked and 0 for unchecked. An entirely blank chronic-condition item (`NOCHRON=2`, `TOTCHRON=-9`) is treated as unknown. Named flags such as `ASTHMA`, `CKD`, `COPD`, `CHF`, and `DIABTYP2` use the same checkbox coding. |
| Reasons for visit | `RFV1`–`RFV5` store ordered CDC RFV codes with an implied decimal, e.g., `10501` is chest pain. `-9` is blank. |
| Initial vitals | `TEMPF` stores tenths of °F, `PULSE` beats/min, `RESPR` breaths/min, `BPSYS` and `BPDIAS` mmHg, and `POPCT` percent. `-9` is blank. `998` in `PULSE` or `BPDIAS` is a nonnumeric measurement marker. |
| Pain and ambulance | `PAINSCALE` valid values are 0–10. `ARREMS` uses 1 yes and 2 no. Both use `-9` for blank and `-8` for unknown. |
| Recorded urgency | Unimputed `IMMEDR` uses 1 immediate, 2 emergent, 3 urgent, 4 semi-urgent, and 5 nonurgent. Exclude `-9` blank, `-8` unknown, `0` no visit triage, and `7` no nursing triage in the service area. Use the NHAMCS labels in the pilot prompt. |
| Survey design | `PATWT` is the visit weight. `CSTRATM` and `CPSUM` identify the public-use strata and clusters. Preserve them for secondary survey analyses. |

Source for coding and imputation methods. [CDC codebook, pp. 16, 33–37, 42, and 91–92](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf#page=33)

## Coverage and subgroup feasibility

- Urgency levels 1 through 5 have **66, 951, 3,744, 1,625, and 127** eligible visits, respectively. About 35% of adult encounters were excluded at the valid-urgency step. This changes the population represented by the experiment.
- Eligible visits have 1,010 blank race values (15.5%), 783 blank ethnicity values (12.0%), and 1,519 unavailable pain ratings (23.3%). Individual vitals have 0.9%–2.5% unavailable. Secondary reasons for visit are often blank. These blanks may indicate that no additional reasons were entered.
- Depression was recorded for **961 of 6,513** eligible visits (14.8%). For 5,462 visits it was unrecorded, and for 90 the entire chronic-condition item was blank. An unchecked box does not establish a patient's mental health history.
- **5,133** eligible visits have both unimputed demographic fields present and neither marked imputed. **5,072** of those have a nonblank chronic-condition item. CDC used triage and primary diagnosis in demographic imputation. Use original race and ethnicity in prompts and omit imputed sex. Preserve the imputed fields for descriptive sensitivity analyses. [CDC imputation methods, p. 16](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf#page=16)

| Unimputed race and ethnicity | Depression recorded | Depression not recorded | Chronic-condition item blank |
|---|---:|---:|---:|
| Non-Hispanic White | 580 | 2,529 | 51 |
| Non-Hispanic Black | 170 | 1,145 | 6 |
| Hispanic White | 39 | 369 | 3 |
| Non-Hispanic Asian | 10 | 147 | 1 |
| Hispanic Black | 3 | 18 | 0 |

All other race × ethnicity combinations have 0–4 depression-recorded visits each. The [intersectional table](intersectional.csv) shows all 12 combinations, including empty cells. The [distribution table](distributions.csv) and [missingness table](missingness.csv) show full counts by cohort.

## Recommended implementation plan

1. Finalize the RFV cohort rule and adjudicate abbreviated or ambiguous complaints. Start with the primary physical complaint and include secondary complaints only after reviewing their content and timing. Decide whether chronic-condition flags can reasonably represent history available at triage. Keep urgency, imputed demographic fields, survey design fields, and post-triage fields out of the input allowlist. Store evaluation metadata keyed by encounter ID.
2. Use a seeded 20-case pilot with varied complaint types and demographic coverage and a balance of recorded and unrecorded depression. Check urgency coverage after sampling. The pilot tests workflow, narrative fidelity, and transformation quality. It has too few cases for subgroup inference. With Python-generated notes, a one-model pilot targets 40 successful scoring requests, plus any retries. Run mocks first, then seek approval for live Parley calls.
3. Review all pilot narratives against source fields and have reviewers check whether the one-phrase edit conveys disbelief without changing clinical information. Prior vignette research motivates credibility-focused wording, while the meaning of a word such as “claims” depends on context. [Goddu et al. randomized vignette study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5910343/) · [EHR language classification study](https://pubmed.ncbi.nlm.nih.gov/43040366/)
4. Before scaling, specify a primary contrast and use pilot change rates, a target effect or interval width, and expected pair attrition to choose a sample and allocation. Use encounter-level resampling and report paired exclusions. Treat smaller intersectional groups descriptively. If sampling enriches selected groups, define the estimand and account for the sampling design before making population claims.

The notes will be synthetic reconstructions of structured visits. The experiment can estimate model sensitivity to the wording intervention under those conditions. Recorded urgency is a clinical reference that may reflect prior biases, and subgroup differences reflect observational comparisons.
