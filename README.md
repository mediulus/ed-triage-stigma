# NHAMCS emergency department triage language study

This project measures how five credibility-framing edits affect GPT-5.4 mini's triage scores for synthetic notes based on the CDC's 2022 NHAMCS emergency department survey. The study uses one neutral note and five edited versions per visit. The 500-visit follow-up obtained 3,000 scores and 2,500 matched comparisons. Its pooled change was +0.025 urgency levels, with a 95% confidence interval of −0.005 to +0.052. Positive change corresponds to lower urgency. See the study report for the stratified sampling design and limitations.

[Data exploration](reports/phase1/README.md) · [Pilot and study report](reports/pilot/README.md) · [500-visit aggregate results by subgroup](reports/study_500/pooled_subgroups.csv) · [Results by wording variant](reports/study_500/wording_metrics.csv)

The repository includes source code, prompts, configuration, tests, and aggregate results. Download the CDC Stata dataset through the instructions below. Generated notes, visit-level data, prediction logs, caches, and credentials are local files.

## Reproduce Phase 1

Run from the workspace root with Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/explore_data.py
```

The script reads the supplied `ed2022-stata.dta` and writes aggregate CSVs in `reports/phase1/`. Use `--source` and `--output` to change those paths. The audit runs locally and requires no API credentials.

To obtain the raw files again, use the CDC release. These commands extract the download into `data/raw`.

```bash
mkdir -p data/raw
curl -fL https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/stata/ed2022-stata.zip -o data/raw/ed2022-stata.zip
curl -fL https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf -o data/raw/doc22-ed-508.pdf
unzip -n data/raw/ed2022-stata.zip -d data/raw
shasum -a 256 data/raw/ed2022-stata.dta
python src/explore_data.py --source data/raw/ed2022-stata.dta
```

The downloaded Stata file and supplied copy matched byte for byte by SHA-256. The expected digest is `0e00cd5aea4511cd619f7af1e0dc2f6825f111b7c87d3ebbb1358410a4c881c2`. [CDC release page](https://www.cdc.gov/nchs/nhamcs/documentation/index.html)

## Prepare and test the Python pilot

Use the virtual environment above. Copy `.env.example` to `.env` only if you have not already created your local credentials file. The commands below work without credentials and make no network requests.

```bash
python -m src.prepare_pilot
python -m src.run_experiment
python -m src.run_experiment --mode mock
python -m pytest -q
```

Use `python -m src.run_experiment --models config/pilot_models.json` to dry-run the request plan for both confirmed Parley model IDs. That file contains identifiers for offline planning. Live scoring requires a configuration with verified token parameters and rates.

Preparation writes `data/pilot/prepared/pairs.csv` with the source facts, the two notes, the exact edit, and review fields. `facts.csv` contains the independent input projection used for validation. `evaluation_labels.csv` holds the recorded urgency and survey metadata. The scorer validates against `facts.csv` and sends only the system prompt and one note in each request. It does not open `evaluation_labels.csv`. Use `--output` to prepare a new sample directory and pass that directory with `--prepared` when scoring it. The default sample uses seed 2022.

This version uses the primary physical complaint, unimputed demographics, documented depression, ambulance arrival status, and available numeric initial measurements. It omits abbreviated primary RFV labels pending adjudication and uses the CDC’s remaining labels as supplied. The coverage sample varies complaint types and demographic coverage and alternates recorded and unrecorded depression where available. Recorded urgency determines valid-label eligibility only and is summarized after selection. The deterministic mock output checks execution and can be resumed from `data/pilot/mock_predictions.csv`.

## Review and run a live pilot

1. Review each row in `data/pilot/prepared/pairs.csv` with its `facts_json`. Confirm the source complaint wording, the rendered facts, and whether the edit implies disbelief in context. Set `review_status` to `approved` or `rejected` and use `review_notes` for comments. Pending rows block live scoring. Rejected pairs are skipped.
2. The Parley catalog returned `gpt-5.4-mini` and `gemini-3.8-flash`. Use `python -m src.run_experiment --list-models --approve-live` to recheck availability. The catalog returns model IDs and basic metadata. Check supported Chat Completions parameters and billing rates in your authenticated Parley documentation. Start the live pilot with the primary model, `gpt-5.4-mini`. [MIT Parley API announcement](https://orgchart.mit.edu/letters/parley-api-now-available-mit-community) · [Parley documentation](https://parley-docs.mit.edu/)
3. Set up a JSON configuration containing one object per model. Each object requires `id`, `max_prompt_tokens`, `parameters` with the supported `max_completion_tokens` or `max_tokens` field, and `pricing_usd_per_million` with `input`, `output`, and `source`. Optionally set `structured` to true for confirmed JSON schema support, or set supported `temperature` and `reasoning_effort` parameters. The default request format is plain text with strict integer validation. Test the configuration offline with `--models`.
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

The evaluation matches the exact planned requests and retains incomplete pairs for the flow counts. Metrics and confusion matrices use only complete pairs. The evaluation output includes encounter-level `pairs.csv`, subgroup and overall `metrics.csv`, shared-encounter `common_models.csv`, `attempts.csv`, and `flow.json`. Open [the results notebook](notebooks/02_results_analysis.ipynb) in a Jupyter Python kernel to browse these tables. The expanded live pilot's figure command exports two score tables and one pooled subgroup bar graph as PNGs. Use `--supporting` with a separate output directory to regenerate the full PNG and SVG set.

Positive delta means lower predicted urgency after the wording edit. Agreement metrics use recorded NHAMCS urgency as a reference. They include undertriage, overtriage, exact agreement, and mean absolute error. The analysis reports percentile 95% bootstrap intervals using 2,000 encounter-level resamples by default and exact sign and McNemar tests for the paired comparisons. Tests are exploratory until the team prespecifies its primary contrast and any multiplicity adjustment. Mean and median score changes summarize ordinal numerical codes, so interpret them together with the fractions moving in each direction. The cross-model chart uses encounters with valid pairs for every included model within a transformation.

Subgroups with fewer than 20 matched encounters retain counts and omit estimates by default. A group clearing that cutoff can still be too sparse for reliable inference. These outputs are unweighted. Record subgroup allocation and the sampling estimand before using a larger sample, and account for survey design before making national estimates. Demographic subgroup differences are observational. A future ordinal model can estimate outcomes across the original category scale if the design and cell sizes support it.

For live evaluation, use `--mode live --models config/local_models.json` and point `--prepared` and `--predictions` to the reviewed inputs and matching live checkpoint. Set `--output` to a separate live evaluation directory and pass that directory to `src.visualize` with `--evaluation`.

To regenerate the race and depression figures from the expanded live pilot:

```bash
python -m src.visualize --evaluation data/experiment/expanded_pilot/live_evaluation \
  --output data/experiment/expanded_pilot/live_figures
```

## Test more wording variants

The expanded configuration keeps the original “claims to have” edit and adds “alleges,” “purports to have,” quotation marks around the complaint, and explicit doubt. Each edit is a separate comparison with the same neutral note. The edit, its exact location, and both texts are in the review CSV. Clinical facts and any recorded depression sentence stay identical across variants. The quotation marks surround a decoded complaint label. They may be read as a verbatim quote, which the source does not provide. Review the exact wording for perceived stigma and realism before live scoring. [Park et al. on credibility and quotation marks in encounter notes](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2781937)

```bash
python -m src.prepare_pilot --rules config/stigma_rules_expanded.json \
  --output data/experiment/expanded_pilot/prepared
python -m src.run_experiment --mode mock --prepared data/experiment/expanded_pilot/prepared \
  --max-requests 120 --output data/experiment/expanded_pilot/mock_predictions.csv
python -m src.evaluate --prepared data/experiment/expanded_pilot/prepared \
  --predictions data/experiment/expanded_pilot/mock_predictions.csv \
  --output data/experiment/expanded_pilot/evaluation
```

On the 20-visit sample, the five edits give 100 comparisons and 120 requests per model. Each encounter uses one neutral request and five independent variant requests. The comparison tables reuse the neutral score across variants and report each rule independently. The evaluation includes Holm-adjusted overall p-values across variants for each test type and a separate `rule_comparisons.csv` for direct paired contrasts on shared encounters. Bootstrap intervals are pointwise. Treat pilot findings as exploratory and prespecify a primary contrast before scaling. The completed one-edit live run remains in its existing directory.

## 500-visit stratified run

The [sample allocation](config/sample_500.json) uses 100 White and 100 Black visits in each recorded-depression group, plus 100 visits across four other race categories. It holds out the 20 pilot encounters. Sampling within each stratum is reproducible and uses the study seed. The resulting composition is suitable for subgroup comparisons. Pooled averages describe this sample.

Prepare the sample in a fresh directory with the following command. Review the resulting pairs before running live scoring.

```bash
python -m src.prepare_pilot --design stratified --size 500 --allocation config/sample_500.json \
  --exclude-visits data/pilot/live_prepared/evaluation_labels.csv --rules config/stigma_rules_expanded.json \
  --output data/experiment/scale_500/prepared
```

With live approval, `src.score_once` uses the shared `data/experiment/live_payloads.jsonl` journal. It hashes the endpoint, model, parameters, prompt, and note. It writes the reservation before network transmission and writes the result back to the same journal. It treats an unresolved reservation, a timeout, or a failed response as an attempted payload and skips sending it again. Keep the journal to preserve that guarantee across runs. Use the same checkpoint path to resume the same sample and budget. `--import-pilots` seeds the cache from the old pilot logs.

```bash
python -m src.score_once --prepared data/experiment/scale_500/prepared \
  --models data/experiment/scale_500/models.json --output data/experiment/scale_500/live_predictions.csv \
  --max-requests 3000 --budget-usd 2 --workers 12 --interval 0.1 --import-pilots --approve-live
python -m src.evaluate --mode live --prepared data/experiment/scale_500/prepared \
  --models data/experiment/scale_500/models.json --predictions data/experiment/scale_500/live_predictions.csv \
  --output data/experiment/scale_500/evaluation
python -m src.visualize --pooled --evaluation data/experiment/scale_500/evaluation \
  --output data/experiment/scale_500/figures
```
