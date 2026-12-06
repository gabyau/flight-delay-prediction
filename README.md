# Flight Delay and Cancellation Prediction

MIT 15.561 (Digital Revolution), Fall 2026, Homework 4.

Predicts, at booking time, the probability that a domestic US flight will be
on time, delayed 15+ minutes, or cancelled/diverted.

> Status: data downloaded and class shares measured. Models and webpage not built yet.

## Design decisions

| Decision | Choice |
|---|---|
| User | A traveler choosing between flights when booking |
| Data | BTS Reporting Carrier On-Time Performance, domestic flights, all US airports |
| Target (3 classes) | On time (arrived < 15 min late); Delayed (arrived 15+ min late); Disrupted (cancelled or diverted) |
| Features | Only what is known at booking: carrier, origin, destination, month, day of week, scheduled departure hour, distance, holiday proximity, historical route rates (computed on training data only) |
| Excluded (leakage) | Departure delay, actual times, taxi times, delay causes, cancellation code, tail number |
| Time split | Train on 2025, test on Jan to Sep 2026 (latest available). Validation for tuning and thresholds comes from the end of the training period |
| Models | LightGBM (gradient boosting) vs. multinomial logistic regression |
| Non-AI baseline | Historical share of each class by carrier, route, month and departure hour |
| Metrics | Per-class PR-AUC, calibration, confusion matrix, precision/recall at a chosen threshold |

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
docs/       Webpage (GitHub Pages)
```

## How to reproduce

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python src/download_data.py      # about 12.3M flights, Jan 2025 to Sep 2026 (roughly 10 minutes)
python src/class_balance.py      # class shares -> results/class_balance.csv
```

Later steps (features, models, evaluation, figures) will be added here as they are built.

## AI use

Built with Claude Code. Prompts and an AI-use note will be included with the
submission, per the course policy.
