# Computing Individual Research Project STW7048CEM

**Billing as Telemetry: Probabilistic Forecasting and Waste Detection in a Cloud Estate Without Utilisation Data**

This is the code for my MSc thesis. It asks one question: how much can a cloud
bill tell you when you have no usage data? The code builds a simulated AWS
estate, reads its bill, forecasts the cost and looks for waste.

## The data is simulated

No real bill is used. A program (`src/synth/generate.py`) makes up 520 days of
hourly billing for three accounts in two regions. Every assumption is written
in that file, and one fixed seed (`20260321`) makes the data repeatable. So
anyone can produce the same 34,325,076 billing lines again.

The data is about 600 MB, so it is not stored here. You generate it yourself
(see below).

## What is in this folder

| Path | What it holds |
|---|---|
| `src/synth/generate.py` | Makes the simulated bill, in the AWS Cost and Usage Report (CUR) layout |
| `src/config.py` | The one place that sets where the data lives |
| `src/ingest.py` | Loads the bill into a DuckDB database |
| `src/pseudonymise.py` | Replaces account and resource identifiers with keyed hashes |
| `src/reconcile.py` | Checks that the totals add up |
| `src/features/two_axis.py` | Sorts each charge into allocation (paying to hold) or demand (paying to use) |
| `src/waste/rules.py` | The waste audit: eight groups of rules, each with a confidence grade |
| `src/waste/discover.py` | Groups resources by behaviour (clustering) |
| `src/waste/model.py` | The learned waste model and the leakage check |
| `src/forecast/` | The forecasting models, the test over 23 dates, and the conformal ranges |
| `src/viz.py` | Draws the seven thesis figures |
| `tests/` | 40 tests, run against a read-only copy of the data |
| `reports/` | The result files that the thesis quotes |
| `figures/` | The seven figures as PNG files |
| `run_pipeline.sh` | Runs every stage in order |

## Setup

You need **Python 3.12** and **[uv](https://docs.astral.sh/uv/)**.

```bash
# 1. Clone the repository
git clone https://github.com/sandeshgrangdan/MSc-DSCI.git

# 2. Enter the project directory
cd MSc-DSCI/computing-individual-research-project-STW7048CEM

# 3. Create the virtual environment and install the dependencies
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# 4. Create the key used to hash identifiers (once)
head -c 32 /dev/urandom | base64 > ~/.msc_pseudonym_salt
```

## Run it

```bash
# 1. Generate the simulated bill (writes data/synthetic/)
python -m src.synth.generate

# 2. Run every stage: ingest, checks, waste audit, forecasts, figures, tests
./run_pipeline.sh
```

To run one stage alone, use its module name, for example
`python -m src.waste.rules`. To run only the tests, use `python -m pytest tests -v`.

The resource identifiers are hashed with your own key, so they will differ from
the ones in `reports/`. The counts and the costs do not depend on the key.

## Result files

| File | What it holds |
|---|---|
| `reports/two_axis_taxonomy.csv` | Each of the 54 kinds of charge and the group it was sorted into |
| `reports/reconciliation.csv` | The checks on the totals |
| `reports/waste_ledger.csv` | 1,393 waste findings over 1,128 resources, with evidence and grade |
| `reports/waste_summary.csv` | Totals per rule, and why four planned rules were dropped |
| `reports/waste_clusters.csv`, `reports/cluster_profiles.csv` | The behaviour groups |
| `reports/missed_waste.csv` | The check of resources that no rule flagged |
| `reports/leakage_analysis.csv` | The 161 rule and feature pairs tested for leakage |
| `reports/forecast_eval.csv` | Every forecast error and range, by model, test date and distance ahead |

## Limits

- The forecasts were tested at the daily level only. The hourly test did not
  finish in the time available.
- Every number describes the simulation, not a real estate.
