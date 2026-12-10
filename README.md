# Flight Delay and Cancellation Prediction

MIT 15.561 (Digital Revolution), Fall 2026, Homework 4.

Predicts, at booking time, the probability that a domestic US flight will be
on time, delayed 15+ minutes, or cancelled/diverted.

The webpage opens with a tool: enter up to four flight options (airline, airports,
date, departure time) and see each one's risk. The model runs in the visitor's
browser (`docs/predict.js` with weights in `docs/model.json`); nothing is sent to a server.

> Live site: https://gabyau.github.io/flight-delay-prediction/

## Design decisions

| Decision | Choice |
|---|---|
| User | A traveler choosing between flights when booking |
| Data | BTS Reporting Carrier On-Time Performance, domestic flights, all US airports |
| Target (3 classes) | On time (arrived < 15 min late); Delayed (arrived 15+ min late); Disrupted (cancelled or diverted) |
| Features | Only what is known at booking: carrier, origin, destination, route, month, day of week, scheduled departure and arrival hour, scheduled duration, distance, days to the nearest federal holiday. Holidays come from calendar rules (for example, Thanksgiving is the fourth Thursday of November), so the tool works for any future date |
| Tested and dropped | Schedule congestion (scheduled flights per origin-hour, destination-hour, origin-day, carrier-day, carrier-origin-day): no gain over route + hour + airport, see results/congestion_check.json. Training year 2023: no gain on 2025 validation weeks, see results/year_check.json |
| Excluded (leakage) | Departure delay, actual times, taxi times, delay causes, cancellation code, tail number |
| Time split | Training and validation on 2024 to 2025 (2023 was tested and dropped: it did not improve 2025 validation weeks, see results/year_check.json); test Jan to Sep 2026 (latest available), all days kept. Validation = a random 15% of whole weeks from the training pool (seed 15561), so multi-day storms are not split between training and validation |
| Excluded from training (non-weather one-offs) | FAA shutdown flight cuts, Nov 7 to 15, 2025 (all carriers); PSA Airlines (OH), Jan 30 to Feb 1, 2025; CrowdStrike outage, Jul 19, 2024 (all carriers) and Jul 19 to 23, 2024 (Delta). Windows chosen where daily disruption share left and returned to its normal level. Storm days are kept |
| Storm check | Test results are also reported without the Jan 24 to 27 and Feb 22 to 24, 2026 storm windows |
| Models | Multinomial logistic regression (the model used in the flight tool) vs. LightGBM (gradient boosting). They tie on validation weeks; on 2026 LightGBM ranks not-on-time risk slightly better and logistic regression ranks cancellations better. Logistic regression is used in the tool because it is as accurate and simpler: each factor has one readable weight, and the browser computes it as a sum |
| Non-AI baseline | Historical share of each class by carrier, route, month and departure hour |
| Headline outcome | Not on time = delayed 15+ min, cancelled or diverted (1 minus the on-time probability). Cancelled/diverted shown as a second layer |
| Risk bands | Low = safest 30%, medium = middle 60%, high = riskiest 10%, cutoffs set on validation predictions. The F1-maximizing threshold is reported for reference but flags over half of flights |
| Metrics | Per-class PR-AUC and ROC-AUC, log loss, calibration by decile, actual rates by risk band and decile |

## Data source

Bureau of Transportation Statistics, Reporting Carrier On-Time Performance
(1987 to present): https://www.transtats.bts.gov/DatabaseInfo.asp?DB_URL=&QO_VQ=EFD

Public domain (US government work). Covers domestic nonstop flights by US
carriers with at least 0.5% of domestic scheduled passenger revenue.
International flights are not included.

## Repository layout

```
src/        Python code (download, features, models, evaluation, export)
tests/      Check that the browser model matches Python
data/raw/   Downloaded BTS files (not committed)
data/processed/  Cleaned data (not committed)
results/    Metrics and figures used on the webpage
docs/       Webpage (GitHub Pages): index.html built by src/build_site.py,
            model.json from src/export_model.py, predict.js and tool.js for the tool
```

## Evaluation data and test cases

- **Test set:** every BTS flight from January to September 2026 (5.3 million flights), held out from training. It is too large for GitHub; `src/download_data.py` downloads it from BTS, and `results/*.json` hold every metric computed on it.
- **Test cases for the webpage tool:** `tests/js_check_cases.json` has 3,000 randomly drawn 2026 test flights, with their inputs and the Python model's probabilities. `node tests/check_predict_js.js` checks that the browser version (`docs/predict.js`) gives the same answers; it runs on a fresh copy of this repository, with no download needed. The result is in `results/js_check.json`.

## How to reproduce

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python src/download_data.py --start 2023-01 --end 2026-09   # about 26M flights (roughly 15 minutes)
python src/class_balance.py      # class shares -> results/class_balance.csv
python src/baseline.py           # non-AI baseline -> results/baseline_metrics.json
python src/models.py             # year check + LightGBM + logistic regression -> results/model_metrics.json (about 10 minutes)
python src/tune.py               # LightGBM variants on validation weeks -> results/tuning.json
python src/evaluate.py           # risk bands, thresholds, deciles, monthly -> results/evaluation.json
python src/data_summary.py       # flight counts per split and excluded event -> results/data_summary.json
python src/export_model.py       # logistic regression weights and route facts -> docs/model.json
node tests/check_predict_js.js   # browser model vs. Python on 3,000 test flights -> results/js_check.json
python src/build_site.py         # webpage -> docs/index.html
```

To try the page locally, serve the folder (the tool loads `model.json`, which
browsers block on `file://` pages):

```bash
python -m http.server --directory docs 8000
```

Every number and chart on the webpage is read from `results/*.json`, so rerunning these steps in order regenerates the page. Model training samples rows with a fixed seed (15561), so results reproduce exactly.

## AI use

Built with Claude Code, an AI coding agent.

- **What the agent did:** found the data source, wrote all the code (download,
  features, models, evaluation, the webpage and the in-browser tool), ran the
  pipeline, and drafted the webpage text.
- **What the student decided:** the problem and its user (a traveler at booking
  time), domestic flights only, the three-outcome target and combining delays with
  cancellations for the headline number, validation on random whole weeks,
  excluding non-weather one-off events from training, risk bands instead of a
  single cutoff, a two-tab site with the tool first, and revisions to the
  webpage's charts and wording.
- **Checks:** every number on the webpage is generated from `results/*.json` by
  `src/build_site.py`; the browser model is checked against Python by
  `tests/check_predict_js.js`.

The full list of prompts is in the appendix of the reflection report.
