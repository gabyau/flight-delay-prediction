# Flight Delay and Cancellation Prediction

MIT 15.561 (Digital Revolution), Fall 2026, Homework 4.

Predicts, at booking time, the probability that a domestic US flight will be
on time, delayed 15+ minutes, or cancelled/diverted.

> Status: pipeline and webpage complete (draft wording).

## Design decisions

| Decision | Choice |
|---|---|
| User | A traveler choosing between flights when booking |
| Data | BTS Reporting Carrier On-Time Performance, domestic flights, all US airports |
| Target (3 classes) | On time (arrived < 15 min late); Delayed (arrived 15+ min late); Disrupted (cancelled or diverted) |
| Features | Only what is known at booking: carrier, origin, destination, month, day of week, scheduled departure hour, distance, holiday proximity, historical route rates (computed on training data only) |
| Tested and dropped | Schedule congestion (scheduled flights per origin-hour, destination-hour, origin-day, carrier-day, carrier-origin-day): no gain over route + hour + airport, see results/congestion_check.json. Training year 2023: no gain on 2025 validation weeks, see results/year_check.json |
| Excluded (leakage) | Departure delay, actual times, taxi times, delay causes, cancellation code, tail number |
| Time split | Training and validation on 2024 to 2025 (2023 was tested and dropped: it did not improve 2025 validation weeks, see results/year_check.json); test Jan to Sep 2026 (latest available), all days kept. Validation = a random 15% of whole weeks from the training pool (seed 15561), so multi-day storms are not split between training and validation |
| Excluded from training (non-weather one-offs) | FAA shutdown flight cuts, Nov 7 to 15, 2025 (all carriers); PSA Airlines (OH), Jan 30 to Feb 1, 2025; CrowdStrike outage, Jul 19, 2024 (all carriers) and Jul 19 to 23, 2024 (Delta). Windows chosen where daily disruption share left and returned to its normal level. Storm days are kept |
| Storm check | Test results are also reported without the Jan 24 to 27 and Feb 22 to 24, 2026 storm windows |
| Models | LightGBM (gradient boosting) vs. multinomial logistic regression |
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
src/        Python code (download, features, models, evaluation)
data/raw/   Downloaded BTS files (not committed)
data/processed/  Cleaned data (not committed)
results/    Metrics and figures used on the webpage
docs/       Webpage (GitHub Pages), built by src/build_site.py
```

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
python src/build_site.py         # webpage -> docs/index.html
```

Every number and chart on the webpage is read from `results/*.json`, so rerunning these steps in order regenerates the page. Model training samples rows with a fixed seed (15561), so results reproduce exactly.

## AI use

Built with Claude Code. Prompts and an AI-use note will be included with the
submission, per the course policy.
