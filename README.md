# Hybrid Non-Markovian SIR + ML Influenza Forecasting Model

A hybrid epidemiological forecasting framework developed for the **Polish Influenza Forecasting Competition (*Złota Maseczka*)**. The task is to predict weekly influenza incidence (cases per 100,000 inhabitants) across all 16 Polish voivodeships during peak winter weeks (ISO weeks 3–7), given limited prior-year data (last 4 ISO weeks of cases, August–November vaccination counts, and December hourly weather) under a strict 30-second runtime budget.

*Developed by Marcin Pizło & Filip Stec.*

## Methodology

To remain robust in a small-sample regime (160 region-week observations across two epidemic seasons, 2025–2026), the pipeline combines a mechanistic point-process model with regularised statistical learning:

1. **Discrete-Time Non-Markovian SIR Point Process (`src/sir_model.py`)**
   - Models daily latent infections with a non-Markovian Gamma-distributed infectious period ($a = 5.0$, $\text{scale} = 1.1$, mean $\approx 5.5$ days) via a discrete survival kernel $G(\tau)$.
   - Weekly reported counts are linked to daily expected incidences through a Poisson likelihood, estimated via Expectation–Maximisation (EM) with an analytical gradient in the M-step.
   - **Offline/Online Split:** Structural calendar effects (`is_ferie` for regional winter school holidays, `is_xmas` for Christmas week reporting dips) are estimated offline across historical seasons. At inference time, a fast 1D online optimisation adapts only the transmission intercept on the 4 available December weeks with $L_2$ shrinkage towards the historical prior ($S_{0,\text{eff}} = 8000$, $\lambda_{\text{intercept}} = 1000$, selected via LOYO grid search).
   - Full mathematical derivation is provided in [`docs/SIR_math_def.pdf`](docs/SIR_math_def.pdf).

2. **BayesianRidge Correction & Log-Space Blending (`src/flu_predict.py`)**
   - A standardised `BayesianRidge` regressor predicts log-incidence from 9 selected features: SIR outputs (`log_sir`, `sir_pred`, `sir_intercept`), 4-week December cumulative incidence, age-stratified vaccination rates (`0–4` and `20–39` per 100k), thermodynamic weather features (mean absolute humidity, max 24h temperature drop), and a week-3 bias indicator (`w_3`).
   - Final predictions are formed as a 30/70 log-space blend between the mechanistic SIR forecast and the BayesianRidge model.

## Validation Results (Leave-One-Year-Out CV)

All models were evaluated using strict Leave-One-Year-Out (LOYO) cross-validation (training on 2025 to predict 2026 and vice versa, with leak-free out-of-fold SIR predictions):

| Model | MAE | RMSLE | MAE (2025) | MAE (2026) |
| :--- | :---: | :---: | :---: | :---: |
| Alternative: Pooled SIR (explicit $\rho = 0.13$, free $S_0$) | 105.88 | 0.616 | 94.15 | 117.61 |
| Standalone Non-Markovian SIR (EM + 1D online adaptation) | 75.56 | 0.416 | 70.12 | 81.01 |
| Ridge Regression ($\alpha = 50$, all features) | 77.49 | 0.377 | 67.66 | 87.31 |
| **Hybrid SIR + BayesianRidge (30/70 blend)** | **70.23** | **0.356** | **59.73** | **80.73** |

## Repository Structure

```text
flu-forecasting-model/
├── docs/
│   └── SIR_math_def.pdf                  # Mathematical specification of the non-Markovian SIR model
├── notebooks/
│   ├── 01_sir_synthetic_demo.ipynb       # Synthetic Weibull-SIR validation & Monte Carlo 95% PI
│   ├── 02_validation_and_ml.ipynb        # SIR grid search, LOYO ML benchmarks & error diagnostics
│   └── 03_alternative_pooled_sir.ipynb   # Alternative pooled multi-outbreak SIR formulation
├── src/
│   ├── data_processing.py                # Data ingestion (e-Zdrowie & Open-Meteo archive API)
│   ├── features.py                       # Epidemiological, vaccination & meteorological features
│   ├── sir_model.py                      # Offline EM-SIR estimation & online 1D adaptation
│   └── flu_predict.py                    # Final competition inference API
├── requirements.txt
└── README.md
