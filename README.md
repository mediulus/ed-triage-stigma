# NHAMCS emergency department triage language study

This study tested whether five edits that question a physical complaint change GPT-5.4 mini's triage scores. The notes were synthesized from structured fields in the CDC's 2022 National Hospital Ambulatory Medical Care Survey (NHAMCS) emergency department public-use file. Each visit had one neutral note and five edited versions.

The 500-visit follow-up obtained 3,000 scores and 2,500 matched comparisons. The average change across all five edits was **+0.025 urgency levels** (95% CI −0.005 to +0.052). Positive change means lower predicted urgency. The **explicit doubt** edit had the largest observed change, **+0.090 levels** (95% CI +0.050 to +0.130), and increased undertriage relative to recorded urgency from **34.8% to 40.2%**. These are exploratory results from an unweighted, stratified sample and one live model.

[Data exploration](reports/phase1/README.md) · [Pilot and study report](reports/pilot/README.md) · [500-visit aggregate results by subgroup](reports/study_500/pooled_subgroups.csv) · [Results by wording variant](reports/study_500/wording_metrics.csv)

The repository includes source code, prompts, configuration, tests, and aggregate results. Download the CDC Stata dataset through the instructions below. Generated notes, visit-level data, prediction logs, caches, and credentials are local files.

## Reproduce Phase 1

Run from the repository root with Python 3.10 or later on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download and extract the CDC Stata file into `data/raw`. The audit runs locally and requires no API credentials.

```bash
mkdir -p data/raw
curl -fL https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/stata/ed2022-stata.zip -o data/raw/ed2022-stata.zip
curl -fL https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf -o data/raw/doc22-ed-508.pdf
unzip -n data/raw/ed2022-stata.zip -d data/raw
shasum -a 256 data/raw/ed2022-stata.dta
python -m src.explore_data --source data/raw/ed2022-stata.dta --output data/pilot/exploration
```

The expected SHA-256 digest for the extracted Stata file is `0e00cd5aea4511cd619f7af1e0dc2f6825f111b7c87d3ebbb1358410a4c881c2`. The published audit tables are in [reports/phase1](reports/phase1). [CDC release page](https://www.cdc.gov/nchs/nhamcs/documentation/index.html)

## Prepare and test the Python pilot

After installing the dependencies and downloading the data, these commands run locally without Parley credentials. The default sample has 20 visits and one wording edit, yielding 40 deterministic mock scores.

```bash
python -m src.prepare_pilot --source data/raw/ed2022-stata.dta
python -m src.run_experiment
python -m src.run_experiment --mode mock
python -m src.evaluate
python -m pytest -q
```

Use `python -m src.run_experiment --models config/pilot_models.json` to dry-run the request plan for both confirmed Parley model IDs. That file contains identifiers for offline planning. Live scoring requires a configuration with verified token parameters and rates.

Preparation writes `data/pilot/prepared/pairs.csv` with the source facts, the two notes, the exact edit, and review fields. `facts.csv` contains the independent input projection used for validation. `evaluation_labels.csv` holds the recorded urgency and survey metadata. The scorer validates against `facts.csv` and sends only the system prompt and one note in each request. It does not open `evaluation_labels.csv`. Use `--output` to prepare a new sample directory and pass that directory with `--prepared` when scoring it. The default sample uses seed 2022.

This version uses the primary physical complaint, unimputed demographics, documented depression, ambulance arrival status, and available numeric initial measurements. It omits abbreviated primary RFV labels and preserves the meaning of the remaining CDC labels. The pilot varies complaints and demographic coverage and alternates recorded and unrecorded depression where available. “Depression unrecorded” describes an unchecked survey item and leaves a patient's depression history unknown. Recorded urgency determines valid-label eligibility and is used for evaluation. Mock scores check the workflow and are saved to `data/pilot/mock_predictions.csv`.

## Review and run a live pilot

1. Copy `.env.example` to `.env` and set `PARLEY_API_KEY`. Review each row in `data/pilot/prepared/pairs.csv` with its `facts_json`. Confirm the source complaint wording, the rendered facts, and whether the edit implies disbelief in context. Set `review_status` to `approved` or `rejected` and use `review_notes` for comments. Pending rows block live scoring. Rejected pairs are skipped.
2. The Parley catalog returned `gpt-5.4-mini` and `gemini-3.8-flash`. Use `python -m src.run_experiment --list-models --approve-live` to recheck availability. The study's live scores came from GPT-5.4 mini. The Gemini identifier was included in the offline mock run. Check supported Chat Completions parameters and billing rates in your authenticated Parley documentation. [Parley documentation](https://parley-docs.mit.edu/)
3. Create `config/local_models.json` with a JSON array containing one object per model. Each object requires `id`, `max_prompt_tokens`, `parameters` with the supported `max_completion_tokens` or `max_tokens` field, and `pricing_usd_per_million` with numeric `input` and `output` rates and a `source`. The live study used plain-text scoring with `max_completion_tokens=64` and no explicit temperature or reasoning setting. Test the request plan offline with `--models`.
4. After explicit approval for paid requests, run the command below with the reviewed configuration and an authorized budget. One model and one edit require up to 40 requests for this sample. The request cap persists across resumes. The live cache records each exact payload before sending it and skips it on later runs, including timeouts and interrupted requests. The budget guard uses configured rate and token estimates. Reconcile estimates against actual Parley billing.

```bash
python -m src.run_experiment --mode live --models config/local_models.json \
  --approve-live --max-requests 40 --budget-usd YOUR_APPROVED_AMOUNT
```

The live checkpoint is `data/pilot/live_predictions.csv` by default. Rerun the same command to reuse successful responses. A separate checkpoint is appropriate for a new sample or a changed model, prompt, or note. For a larger randomly sampled design after pilot review, use `python -m src.prepare_pilot --design random --size N --output data/experiment/prepared` and pass the new prepared directory, output checkpoint, request cap, and budget to the scorer. Review the sampling estimand and subgroup allocation before using a simple random sample for inference.

## Evaluate paired predictions and generate figures

Use the two-model mock checkpoint to reproduce the offline evaluation.

```bash
python -m src.run_experiment --mode mock --models config/pilot_models.json \
  --max-requests 80 --output data/pilot/two_model_mock_predictions.csv
python -m src.evaluate --predictions data/pilot/two_model_mock_predictions.csv \
  --models config/pilot_models.json
```

The evaluation matches the exact planned requests and retains incomplete pairs for the flow counts. Metrics and confusion matrices use only complete pairs. Outputs include encounter-level `pairs.csv`, `metrics.csv`, `pooled_subgroups.csv`, direct `rule_comparisons.csv`, shared-encounter `common_models.csv`, `attempts.csv`, and `flow.json`. Open [the results notebook](notebooks/02_results_analysis.ipynb) in a Jupyter Python kernel after generating the local tables. Use `--supporting` with a separate output directory to regenerate the full PNG and SVG set.

The five ordered NHAMCS urgency codes run from 1 (immediate) to 5 (nonurgent). Delta is the edited-note score minus the neutral-note score. Positive delta means lower predicted urgency. Undertriage means the model's score is numerically greater than the recorded reference. The pooled estimate averages the five deltas within each visit with all variants scored and gives each complete visit equal weight. The evaluation uses pointwise percentile 95% intervals from 2,000 encounter-bootstrap resamples by default. The exact sign test compares change directions and the exact McNemar test compares paired undertriage. Holm adjustment is applied separately across wording variants for each overall test family and model. These analyses are exploratory.

The default cutoff of 20 matched visits suppresses subgroup estimates in `metrics.csv`. The local pooled file retains small groups for descriptive review, and the [published pooled CSV](reports/study_500/pooled_subgroups.csv) includes groups with at least 20 complete visits. Estimates are unweighted and describe the selected sample. Demographic differences are observational, and the recorded triage reference can reflect prior clinical bias.

For live evaluation, use `--mode live --models config/local_models.json` and point `--prepared` and `--predictions` to the reviewed inputs and matching live checkpoint. Set `--output` to a separate live evaluation directory and pass that directory to `src.visualize` with `--evaluation`.

## Test more wording variants

The expanded configuration keeps the original “claims to have” edit and adds “alleges,” “purports to have,” quotation marks around the complaint, and explicit doubt. Each edit is a separate comparison with the same neutral note. The edit, its exact location, and both texts are in the review CSV. Clinical facts and any recorded depression sentence stay identical across variants. The quotation marks surround a decoded complaint label. They may be read as a verbatim quote, which the source does not provide. Review the exact wording for perceived stigma and realism before live scoring. [Park et al. on credibility and quotation marks in encounter notes](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2781937)

```bash
python -m src.prepare_pilot --source data/raw/ed2022-stata.dta --rules config/stigma_rules_expanded.json \
  --output data/experiment/expanded_pilot/prepared
python -m src.run_experiment --mode mock --prepared data/experiment/expanded_pilot/prepared \
  --max-requests 120 --output data/experiment/expanded_pilot/mock_predictions.csv
python -m src.evaluate --prepared data/experiment/expanded_pilot/prepared \
  --predictions data/experiment/expanded_pilot/mock_predictions.csv \
  --output data/experiment/expanded_pilot/evaluation
```

On the 20-visit sample, the five edits give 100 comparisons and 120 requests per model. Each encounter uses one neutral request and five independent variant requests. The comparison tables reuse the neutral score across variants and report each rule independently. The evaluation includes Holm-adjusted overall p-values across variants for each test type and a separate `rule_comparisons.csv` for direct paired contrasts on shared encounters. Bootstrap intervals are pointwise. Treat pilot findings as exploratory and prespecify a primary contrast before scaling. The completed one-edit live run remains in its existing directory.

## 500-visit stratified run

The [sample allocation](config/sample_500.json) uses 100 visits in each of the four White or Black × recorded or unrecorded depression strata, plus 100 visits across four other race categories. It holds out the 20 pilot visits. Sampling within each stratum is reproducible with the study seed. Pooled averages describe this sample.

Generate the offline 20-visit pilot above first. Its evaluation labels contain the encounter IDs needed for the holdout. Prepare the 500-visit sample in a fresh directory. The historical live predictions are local study artifacts. Re-scoring the same sample through Parley may produce different results.

```bash
python -m src.prepare_pilot --source data/raw/ed2022-stata.dta --design stratified \
  --size 500 --allocation config/sample_500.json \
  --exclude-visits data/pilot/prepared/evaluation_labels.csv --rules config/stigma_rules_expanded.json \
  --output data/experiment/scale_500/prepared
```

Review the 500-visit pairs and create `config/local_models.json` as described above before a separately approved live run. `src.score_once` hashes the endpoint, model, parameters, prompt, and note. It records reservations and results in `data/experiment/live_payloads.jsonl`. It skips any previously reserved payload, including unresolved or failed requests, and reuses valid scores. Keep the journal and use the same checkpoint path to preserve request and budget accounting. `--import-pilots` can import the two historical pilot checkpoints when those files exist locally.

```bash
python -m src.score_once --prepared data/experiment/scale_500/prepared \
  --models config/local_models.json --output data/experiment/scale_500/live_predictions.csv \
  --max-requests 3000 --budget-usd YOUR_APPROVED_AMOUNT --workers 12 --interval 0.1 --approve-live
python -m src.evaluate --mode live --prepared data/experiment/scale_500/prepared \
  --models config/local_models.json --predictions data/experiment/scale_500/live_predictions.csv \
  --output data/experiment/scale_500/evaluation
python -m src.visualize --pooled --evaluation data/experiment/scale_500/evaluation \
  --output data/experiment/scale_500/figures
```
