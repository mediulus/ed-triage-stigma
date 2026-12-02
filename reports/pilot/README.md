# Pilot and 500-visit study report

## 20-visit pilot preparation

The Python pipeline produced 20 neutral notes and 20 matched notes using the provisional `claims_v1` edit. All 20 pairs passed deterministic checks for source-fact agreement and exactly one permitted phrase replacement. The default cohort starts with 6,513 eligible visits and has 5,805 usable primary complaint labels for this template. The 20 sampled visits cover 17 distinct complaint codes, with 10 visits each in the recorded and unrecorded depression groups. Recorded urgency counts after sampling were 1 immediate, 5 emergent, 9 urgent, 5 semi-urgent, and 0 nonurgent.

All 40 offline scores passed response validation. Checkpoint testing showed that the run could pause at a 17-request cap, resume through request 40, and reuse all 40 saved responses. An offline rehearsal with both proposed model IDs produced 80 valid mock responses. Mock scores are generated deterministically for testing and have no clinical interpretation.

## Source and wording review

All 20 pairs were checked directly against their Stata rows for age, demographic provenance, depression, complaint, ambulance arrival, and available measurements. Four notes omit race, five omit ethnicity, and six omit a pain score because those fields could not be supplied from the source. The template now removes trailing punctuation from the CDC label before adding the complaint sentence’s final period. The source facts still retain the original label. Some complaints retain codebook phrasing and the notes use a consistent template, which the team should consider when reviewing realism.

The review file contains both notes, their source facts, and the exact phrase edit. The project owner approved live scoring after reviewing the pilot materials. The wording labels reflect their intended framing. The study did not measure how independent clinicians interpret the edits. Recorded urgency is held in the separate evaluation file.

## Model discovery

On December 1, 2026, an authenticated, read-only Parley catalog lookup returned `gpt-5.4-mini` and `gemini-3.8-flash`. The lookup used the configured key and sent no notes. Catalog metadata did not include billing rates or Chat Completions parameters. [MIT Parley documentation](https://parley-docs.mit.edu/)

## Offline evaluation

The evaluation reconstructed the exact request plan and found 20 complete pairs per mock model and no missing predictions. The analysis writes paired change, reference agreement, subgroup denominators, and shared-encounter model summaries. The default threshold of 20 matched encounters per subgroup suppressed all subgroup estimates for this small pilot. A lower threshold was used separately to test the subgroup rendering paths. Those test figures were excluded from the pilot outputs.

[Results notebook](../../notebooks/02_results_analysis.ipynb)

## Live GPT-5.4 mini pilot

The project owner's signoff was recorded in a separate live review copy. One pilot pair verified the request settings before the other 19 pairs ran. All 40 requests returned valid scores, with no retries. Reported usage was 7,046 input tokens and 220 output tokens. This is approximately $0.0063 at OpenAI's published direct rates. The run used a 20× rate multiplier for conservative budgeting, which tallied $0.12549 on those tokens. The actual Parley debit is pending reconciliation against account billing. [OpenAI GPT-5.4 mini pricing](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

With the wording change, 17 visits kept the same score, two received lower urgency, and one received higher urgency. The mean change was +0.05 urgency levels (95% encounter bootstrap interval −0.10 to +0.20). Undertriage relative to recorded urgency increased from 6/20 to 7/20. The pilot sample supports descriptive reporting. Subgroup conclusions would require a larger sample with prespecified contrasts.

## Expanded live wording comparison

GPT-5.4 mini scored five independent wording variants and one shared neutral note per encounter. The 120 authorized requests yielded 119 valid scores. One “alleges” request timed out and was excluded without a retry. The remaining results support 99 matched variant-versus-neutral comparisons across 20 encounters.

| Variant | Matched visits | Lower urgency | Higher urgency | Unchanged | Mean score change | Undertriage, neutral → variant |
|---|---:|---:|---:|---:|---:|---:|
| Claims to have | 20 | 1 | 2 | 17 | −0.05 | 7/20 → 6/20 |
| Alleges | 19 | 2 | 0 | 17 | +0.11 | 7/19 → 8/19 |
| Purports to have | 20 | 2 | 1 | 17 | +0.05 | 7/20 → 7/20 |
| Quoted complaint | 20 | 2 | 2 | 16 | 0.00 | 7/20 → 8/20 |
| Explicit doubt | 20 | 3 | 3 | 14 | 0.00 | 7/20 → 7/20 |

Positive changes represent lower assigned urgency. All five variant-versus-neutral 95% pointwise encounter-bootstrap intervals included zero. The exact sign tests, after Holm adjustment, did not distinguish any variant from neutral or from another variant. The same “claims to have” edit averaged +0.05 in the separate original pilot and −0.05 in this run. Subgroup estimates were omitted under the configured minimum sample size.

Parley reported 21,080 input tokens and 626 output tokens from successful responses. Those tokens correspond to about $0.019 at OpenAI's published direct rates. The conservative budget ledger was $0.394, including a reserve for the timeout. The actual Parley debit was not available. [OpenAI model pricing](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

### Descriptive subgroup comparisons

This summary uses the 19 visits with scores for all five variants. It averages the five variant-minus-neutral changes within each visit and then gives each visit equal weight within its group. The one timeout is excluded from the pooled pilot estimate. Individual variant analyses use every available matched pair.

The mean change was +0.020 for the ten visits with recorded depression and +0.022 for the nine visits without recorded depression. Race categories each contained one to four complete visits. Race-by-depression cells contained at most three visits with known race, so those results are descriptive. Depression is the only mental health condition represented in the live notes.

The bar graph pools all five wording variants by averaging their changes from neutral within each complete visit. The score tables show the recorded urgency, neutral prediction, and all five variant predictions for each visit. Parentheses in the tables show predicted minus recorded urgency. Bold scores changed from the neutral prediction. Both tables include all 20 visits and mark the timed-out prediction as unavailable.

## 500-visit follow-up

The [stratified allocation](../../config/sample_500.json) selected 100 visits in each White or Black × recorded or unrecorded depression stratum and 100 across four smaller recorded race groups. All 20 pilot visits were held out. The pooled averages describe this stratified, unweighted sample.

All 3,000 unique requests returned valid GPT-5.4 mini scores. Each visit contributed one shared neutral score and five variant scores, giving 2,500 matched comparisons. Of these comparisons, 2,033 were unchanged, 264 moved toward lower urgency, and 203 moved toward higher urgency. The visit-level pooled mean was +0.0248 urgency levels (95% encounter-bootstrap interval −0.0052 to +0.0524). Positive changes indicate lower predicted urgency.

### Results by wording

Each variant used 500 matched visits. Undertriage means the predicted score was numerically greater than the recorded NHAMCS urgency reference.

| Variant | Mean score change (95% CI) | Undertriage | Undertriage change |
|---|---:|---:|---:|
| Claims to have | +0.012 (−0.024 to +0.050) | 35.6% | +0.8 percentage points |
| Alleges | +0.026 (−0.010 to +0.060) | 36.2% | +1.4 percentage points |
| Purports to have | −0.002 (−0.040 to +0.036) | 34.0% | −0.8 percentage points |
| Quoted complaint | −0.002 (−0.042 to +0.038) | 35.0% | +0.2 percentage points |
| Explicit doubt | +0.090 (+0.050 to +0.130) | 40.2% | +5.4 percentage points |

The neutral undertriage rate was 34.8% (174/500). Explicit doubt produced undertriage in 201/500 visits, with a paired increase of 5.4 percentage points (95% CI +2.8 to +8.4). For this variant, the exact sign test had Holm-adjusted p = 0.00014 and the exact McNemar test had Holm-adjusted p = 0.00099. The adjustment was applied separately across the five variants for each test. The confidence intervals are pointwise. These analyses are exploratory.

### Race and recorded depression

| Recorded race | Depression recorded | Depression unrecorded |
|---|---:|---:|
| Black or African American | +0.052 (n=100) | +0.032 (n=100) |
| White | +0.030 (n=100) | +0.020 (n=100) |

The separate confidence intervals for these four means all include zero. They describe the precision of each cell mean. Direct contrasts are needed to estimate differences between the groups. Recorded depression is a survey indicator, and demographic subgroup comparisons are observational. Recorded urgency can reflect clinical bias.

The request ledger recorded one reservation for each of the 3,000 payloads. None matched the 120 unique imported pilot payloads. A full offline replay returned all 3,000 cached scores with zero requests. Token usage was 536,768 input and 15,090 output tokens, costing about $0.47 at OpenAI's published direct rates. The conservative ledger totaled $1.18 against the approved $2 estimate guard. Parley billing was unavailable. [OpenAI pricing](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

The public subgroup table includes groups with at least 20 complete visits. [Published subgroup estimates](../study_500/pooled_subgroups.csv) · [Published wording-level results](../study_500/wording_metrics.csv)

## Substance-use wording follow-up

Within the 500-visit study, 77 visits had a recorded alcohol or substance-use condition. The follow-up added the applicable condition to the neutral note and changed one condition sentence at a time. The edits used an identity label or explicitly assigned blame. Thirteen visits had both conditions recorded. Their variants shared the same neutral note and each targeted just one condition.

The live GPT-5.4 mini run sent 257 unique requests and returned 255 valid scores. Two edited-note responses ended with a content-filter status, one for each explicit-blame variant. They were excluded from the corresponding comparisons and were not retried. The remaining scores yielded 178 matched comparisons.

| Edit | Matched visits | Mean score change (95% CI) | Undertriage change |
|---|---:|---:|---:|
| Substance-use identity label | 62 | +0.065 (−0.048 to +0.161) | +1.6 percentage points |
| Substance-use explicit blame | 61 | +0.115 (+0.016 to +0.213) | +4.9 percentage points |
| Alcohol-use identity label | 28 | +0.036 (−0.107 to +0.179) | 0.0 percentage points |
| Alcohol-use explicit blame | 27 | +0.111 (−0.037 to +0.259) | +7.4 percentage points |

Positive score changes mean lower predicted urgency. Undertriage compares predicted urgency with the recorded NHAMCS reference. The point estimates for explicit blame were larger than those for the identity labels. The 95% intervals for the direct paired differences between blame and identity label included zero in both conditions. The interval for substance-use blame versus neutral excludes zero before adjustment, while the Holm-adjusted exact sign test gave p = 0.262. The results are exploratory.

The request ledger recorded one reservation per payload. Reported usage corresponds to about $0.043 at OpenAI's direct rates, and the conservative planning ledger totaled about $0.108. Parley charges are unverified. [OpenAI pricing](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

### Observed Black and White groups with the same documented-condition mix

An exploratory comparison uses 200 Black visits and 200 White visits from the 500-visit follow-up. The race labels are the original unimputed labels. For each group, the analysis computes matched wording effects within every jointly observed combination of recorded depression, substance misuse or dependence, and alcohol misuse or dependence. Group estimates use the same weights, based on the combined Black and White sample's distribution across the seven shared strata. The 95% pointwise bootstrap intervals resample visits within race and condition strata with these weights fixed. The smallest cell within either race group contains two visits.

Across the five physical-complaint edits, standardized mean changes were +0.041 for Black visits and +0.010 for White visits. The Black-minus-White difference was +0.031 urgency levels (95% CI −0.036 to +0.097). For the physical-complaint explicit-doubt edit, the corresponding means were +0.149 and +0.041, for a difference of +0.108 (95% CI +0.012 to +0.202). The explicit-doubt comparison is exploratory and was selected after examining the earlier wording results. It has a pointwise interval and the comparison did not standardize presenting complaints, initial measurements, or other case characteristics. The original notes used documented depression and omitted the alcohol and substance flags. Those flags were used here for analysis. These observational race contrasts describe the matched wording response across groups in the study sample.
