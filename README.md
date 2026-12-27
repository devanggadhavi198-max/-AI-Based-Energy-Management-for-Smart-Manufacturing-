# AI-Based Predictive Energy Management thesis code

Forecasts 15-minute industrial electricity consumption (UCI *Steel Industry Energy Consumption*, ID 851, CC BY 4.0)
with a naive baseline, Linear Regression, Random Forest, XGBoost, LSTM and BiLSTM, and carries the best forecast into a
rule-based load-shifting scenario (cost, CO2, peak demand).

## Setup
```bash
python3.12 -m venv .venv312   # Python 3.12: TensorFlow crashes on Apple's system Python 3.9
.venv312/bin/pip install -r requirements.txt
brew install libomp            # macOS only: OpenMP runtime needed by XGBoost
```
The raw file is included at `data/raw/Steel_industry_data.csv` (UCI Machine Learning Repository, dataset 851,
Sathishkumar V E and Shin, C., 2021, DOI 10.24432/C52G8C, licence CC BY 4.0). Its SHA-256 is checked against `src/config.py`.

## Reproduce everything
```bash
.venv312/bin/python run_all.py          # all phases, raw CSV -> results/
.venv312/bin/python -m pytest tests      # leakage, split-ordering, energy-conservation and significance tests
```
Every script also runs standalone, e.g. `.venv312/bin/python -m src.scenario`.

## Outputs
The metric tables, predictions and figures of the reported run are included in `results/`; `run_all.py` regenerates them and the trained models (about 30 min on an Apple M2 CPU).

| Output (numbers as in the thesis) | File |
|---|---|
| Table 5 dataset characteristics | `results/metrics/table04_dataset_overview.csv` |
| Table 6 engineered feature groups | `results/metrics/table05_features.csv` |
| Table 9 scenario assumptions | `results/metrics/table07_assumptions.csv` |
| Table 11 hyperparameters | `results/metrics/table10_hyperparameters.csv` |
| Table 13 descriptive statistics | `results/metrics/table11_descriptive_stats.csv` |
| Table 14 model performance | `results/metrics/table12_model_performance.csv` |
| Table 15 error by operating regime | `results/metrics/error_by_regime.csv` |
| Table 16 scenario results | `results/metrics/table13_scenario_results.csv`, `table13_scenario_change.csv` |
| Table 17 scenario outcome by forecast | `results/metrics/table13d_forecast_value.csv`; constant forecast of 200 kWh: `table13f_constant_forecast.csv` |
| Table 18 sensitivity | `results/metrics/table13b_sensitivity.csv` |
| Table 19 Diebold-Mariano tests (H1, H2a) | `results/metrics/table_dm_tests.csv` |
| Table 21 validation error and search time | `results/metrics/appendixB_validation.csv` |
| Table 22 individual deep learning runs | `results/metrics/appendixB_dl_per_seed.csv` |
| Table 23 variables of the dataset | `results/metrics/table04b_variables.csv` |
| Figures 8 to 12 | `results/figures/fig07_...` to `fig11_...` (PDF for LaTeX, PNG for preview) |
| Split boundaries, seeds, versions | `results/metrics/split_boundaries.csv`, `run_info.csv` |

The numbers in the file names are internal and differ from the table and figure numbers of the thesis; `fig12_cost_co2` is not used in the thesis.

## Design decisions enforced in code
- Target `Usage_kWh` at t+1; every feature uses information up to t (tested in `tests/test_leakage.py`).
- `CO2(tCO2)` is never a feature; electrical variables enter only at t (one step before the target).
- The raw file stores the 00:00 reading under the day it closes; the loader moves it to the next calendar day, after which spacing is uniform.
- Tree models and sequence models see the same 96-step (24 h) history: lags y(t)…y(t-3), y(t-95) and 4/96-step rolling statistics vs. a 96-step window.
- Chronological 70/15/15 split, scaler fitted on training data only, fixed seeds (`src/config.py`), three seeds for LSTM/BiLSTM.
- The scenario function `src/scenario.run_scenario` is the single implementation for the pipeline and the prototype.

## Environment used
Apple M2, macOS, CPU only, Python 3.12; library versions are written to `results/metrics/run_info.csv` on every run.
