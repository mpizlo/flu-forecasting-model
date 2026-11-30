# 1. INFORMACJE O ZESPOLE I WSPÓŁPRACOWNIKACH

'''
Zespół: [WPISZCIE IMIONA I NAZWISKA].
Model: jest wyłącznie dziełem Zespołu.
Implementacja: [OPIS EWENTUALNEGO UŻYCIA AI].
'''

# 2. IMPORT UŻYWANYCH MODUŁÓW/BIBLIOTEK (wyłącznie biała lista konkursu)

import numpy as np
import pandas as pd
from scipy import optimize, stats

# ==============================================================================
# PARAMETRY WYUCZONE OFFLINE (JAWNE WAGI W KODZIE)
# ==============================================================================

# 1. Parametry silnika SIR (z fit_sir_offline na pełnej historii 2025 + 2026)
SIR_S0_EFF = 8000.0
SIR_N = 100_000.0
SIR_L2_INTERCEPT = 1000.0
SIR_GAMMA_A = 5.0
SIR_GAMMA_SCALE = 1.1

# PODMIEŃ poniższe 3 liczby wynikiem `fit_sir_offline` na pełnym `infected_full.csv`
# (poniżej wpisano przybliżenie z sir_preds.csv, żeby kod działał od ręki):
THETA_HIST = {
    "Intercept": 1.062480,
    "is_ferie": -0.150000,
    "is_xmas": -0.350000,
}

# 2. Wagi BayesianRidge + StandardScaler (wyuczone na 160 wierszach 2025+2026)
# Kolejność cech:
# ["log_sir", "sir_pred", "sir_intercept", "log_inf_sum_4w", "ferie_part", "abs_hum_mean", "temp_max_drop_24h"]
BLEND_W_SIR = 0.30
ML_INTERCEPT = 5.503102
ML_COEF = np.array(
    [0.125309, 0.274588, -0.126669, -0.135256, -0.000976, -0.043272, 0.008132],
    dtype=float,
)
SCALER_MEAN = np.array(
    [5.468706, 259.417027, 1.062480, 5.676788, 0.412500, 5.293047, -4.926432],
    dtype=float,
)
SCALER_SCALE = np.array(
    [0.473865, 98.595670, 0.026891, 0.741338, 0.719266, 0.298981, 1.314253],
    dtype=float,
)

# 3. Kalendarz ferii zimowych (tygodnie ISO 1..7) -> lista [tydzień_1_ferii, tydzień_2_ferii]
FERIE_WEEKS = {
    2025: {
        "KUJAWSKO-POMORSKIE": [4, 5], "LUBUSKIE": [4, 5], "MAŁOPOLSKIE": [4, 5],
        "ŚWIĘTOKRZYSKIE": [4, 5], "WIELKOPOLSKIE": [4, 5],
        "PODLASKIE": [5, 6], "WARMIŃSKO-MAZURSKIE": [5, 6],
        "DOLNOŚLĄSKIE": [6, 7], "MAZOWIECKIE": [6, 7], "OPOLSKIE": [6, 7],
        "ZACHODNIOPOMORSKIE": [6, 7],
        "LUBELSKIE": [], "ŁÓDZKIE": [], "PODKARPACKIE": [], "POMORSKIE": [], "ŚLĄSKIE": [],
    },
    2026: {
        "MAZOWIECKIE": [4, 5], "POMORSKIE": [4, 5], "PODLASKIE": [4, 5],
        "ŚWIĘTOKRZYSKIE": [4, 5], "WARMIŃSKO-MAZURSKIE": [4, 5],
        "DOLNOŚLĄSKIE": [6, 7], "KUJAWSKO-POMORSKIE": [6, 7], "ŁÓDZKIE": [6, 7],
        "ZACHODNIOPOMORSKIE": [6, 7], "MAŁOPOLSKIE": [6, 7], "OPOLSKIE": [6, 7],
        "PODKARPACKIE": [], "LUBELSKIE": [], "WIELKOPOLSKIE": [], "LUBUSKIE": [], "ŚLĄSKIE": [],
    },
    # UZUPEŁNIJCIE dokładne tygodnie ISO ferii na rok 2027 wg kalendarza MEN:
    2027: {
        "PODKARPACKIE": [3, 4], "LUBELSKIE": [3, 4], "ŁÓDZKIE": [3, 4],
        "POMORSKIE": [3, 4], "ŚLĄSKIE": [3, 4],
        "PODLASKIE": [4, 5], "WARMIŃSKO-MAZURSKIE": [4, 5],
        "KUJAWSKO-POMORSKIE": [5, 6], "LUBUSKIE": [5, 6], "MAŁOPOLSKIE": [5, 6],
        "ŚWIĘTOKRZYSKIE": [5, 6], "WIELKOPOLSKIE": [5, 6],
        "DOLNOŚLĄSKIE": [7, 8], "MAZOWIECKIE": [7, 8], "OPOLSKIE": [7, 8],
        "ZACHODNIOPOMORSKIE": [7, 8],
    },
}


# ==============================================================================
# POMOCNICZE FUNKCJE SILNIKA SIR (BEZ PATSY)
# ==============================================================================
def _build_survival_kernel(max_lag_days: int) -> np.ndarray:
    recovery_dist = stats.gamma(a=SIR_GAMMA_A, scale=SIR_GAMMA_SCALE)
    lags = np.arange(1, max_lag_days + 1, dtype=float) - 0.5
    return np.clip(np.asarray(recovery_dist.sf(lags), dtype=float), 0.0, 1.0)


def _make_design_matrix(is_ferie_weekly: np.ndarray, is_xmas_weekly: np.ndarray) -> np.ndarray:
    f_daily = np.repeat(np.asarray(is_ferie_weekly, dtype=float), 7)
    x_daily = np.repeat(np.asarray(is_xmas_weekly, dtype=float), 7)
    return np.column_stack([np.ones_like(f_daily), f_daily, x_daily])


def _reconstruct_daily_states(
    weekly_infections: np.ndarray,
    S0: float,
    I0: float,
    survival_kernel: np.ndarray,
    daily_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_weeks = len(weekly_infections)
    n_days = n_weeks * 7

    if daily_weights is None:
        Z_daily = np.repeat(weekly_infections / 7.0, 7)
    else:
        w_mat = daily_weights.reshape(n_weeks, 7)
        w_sum = np.sum(w_mat, axis=1, keepdims=True)
        w_norm = np.where(w_sum > 0.0, w_mat / w_sum, 1.0 / 7.0)
        Z_daily = (weekly_infections[:, None] * w_norm).ravel()

    cum_inf_before = np.concatenate([[0.0], np.cumsum(Z_daily[:-1])])
    S_daily = np.maximum(S0 - cum_inf_before, 0.0)

    I_eff_daily = np.zeros(n_days, dtype=float)
    max_lag = len(survival_kernel)
    for d in range(n_days):
        init_c = I0 * survival_kernel[d] if d < max_lag else 0.0
        max_tau = min(d, max_lag)
        past_c = np.dot(Z_daily[d - max_tau : d][::-1], survival_kernel[:max_tau]) if max_tau > 0 else 0.0
        I_eff_daily[d] = init_c + past_c

    return Z_daily, S_daily, I_eff_daily


def _predict_sir_online(
    dec_weekly_infections: np.ndarray,
    dec_is_ferie: np.ndarray,
    dec_is_xmas: np.ndarray,
    future_is_ferie: np.ndarray,
    future_is_xmas: np.ndarray,
) -> dict:
    y_dec = np.asarray(dec_weekly_infections, dtype=float)
    mean_inf_days = SIR_GAMMA_A * SIR_GAMMA_SCALE
    I0 = max(float(y_dec[0]) * (mean_inf_days / 7.0), 0.5)

    X_dec = _make_design_matrix(dec_is_ferie, dec_is_xmas)
    X_fut = _make_design_matrix(future_is_ferie, future_is_xmas)

    max_kernel_days = (len(y_dec) + len(future_is_ferie)) * 7 + 60
    survival_kernel = _build_survival_kernel(max_kernel_days)

    Z_daily, S_daily, I_eff_daily = _reconstruct_daily_states(
        y_dec, S0=SIR_S0_EFF, I0=I0, survival_kernel=survival_kernel, daily_weights=None
    )

    intercept_hist = THETA_HIST["Intercept"]
    fixed_effects = np.array([0.0, THETA_HIST["is_ferie"], THETA_HIST["is_xmas"]], dtype=float)
    intercept_curr = intercept_hist
    n_weeks_dec = len(y_dec)

    def obj_1d(intercept_val: float) -> float:
        th_vec = fixed_effects.copy()
        th_vec[0] = intercept_val
        beta_d = np.exp(np.clip(X_dec @ th_vec, -20.0, 10.0))
        m_d = S_daily * (1.0 - np.exp(-(beta_d / SIR_N) * I_eff_daily))
        mu_w = np.maximum(m_d.reshape(n_weeks_dec, 7).sum(axis=1), 1e-12)
        nll = -np.sum(y_dec * np.log(mu_w) - mu_w)
        reg = 0.5 * SIR_L2_INTERCEPT * ((intercept_val - intercept_hist) ** 2)
        return float(nll + reg)

    for _ in range(4):
        res = optimize.minimize_scalar(
            obj_1d,
            bounds=(intercept_hist - 1.5, intercept_hist + 1.5),
            method="bounded",
        )
        intercept_curr = float(res.x)
        th_curr = fixed_effects.copy()
        th_curr[0] = intercept_curr
        beta_d = np.exp(np.clip(X_dec @ th_curr, -20.0, 10.0))
        m_d = S_daily * (1.0 - np.exp(-(beta_d / SIR_N) * I_eff_daily))
        weights = np.where(m_d > 1e-12, m_d, 1.0)
        Z_daily, S_daily, I_eff_daily = _reconstruct_daily_states(
            y_dec, S0=SIR_S0_EFF, I0=I0, survival_kernel=survival_kernel, daily_weights=weights
        )

    th_final = fixed_effects.copy()
    th_final[0] = intercept_curr
    beta_fut = np.exp(np.clip(X_fut @ th_final, -20.0, 10.0))

    n_hist_days = len(Z_daily)
    n_fut_days = X_fut.shape[0]
    max_lag = len(survival_kernel)
    Z_all = np.concatenate([Z_daily, np.zeros(n_fut_days)])
    S_curr = max(float(S_daily[-1] - Z_daily[-1]), 0.0)
    Z_fut = np.zeros(n_fut_days)

    for h in range(n_fut_days):
        d = n_hist_days + h
        init_c = I0 * survival_kernel[d] if d < max_lag else 0.0
        max_tau = min(d, max_lag)
        past_Z = Z_all[d - max_tau : d][::-1]
        I_eff = init_c + np.dot(past_Z, survival_kernel[:max_tau])
        exp_Z = S_curr * (1.0 - np.exp(-(beta_fut[h] / SIR_N) * I_eff))
        Z_fut[h] = exp_Z
        Z_all[d] = exp_Z
        S_curr = max(S_curr - exp_Z, 0.0)

    all_fut_weekly = Z_fut.reshape(len(future_is_ferie), 7).sum(axis=1)
    return {
        "sir_pred": all_fut_weekly[-5:],        # tygodnie 3..7
        "all_future_pred": all_fut_weekly,      # tygodnie 1..7
        "intercept": intercept_curr,
    }


def _extract_weather_features(df_wea: pd.DataFrame | None) -> tuple[float, float]:
    """Zwraca (abs_hum_mean, temp_max_drop_24h) zgodne 1:1 z train_features.csv."""
    if df_wea is None or len(df_wea) == 0:
        return float(SCALER_MEAN[5]), float(SCALER_MEAN[6])

    try:
        temp = pd.to_numeric(df_wea["temperature_2m (°C)"], errors="coerce").to_numpy(dtype=float)
        rh = pd.to_numeric(df_wea["relative_humidity_2m (%)"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(temp) & np.isfinite(rh)
        if np.any(valid):
            t_v = temp[valid]
            rh_v = rh[valid]
            ah = (6.112 * np.exp((17.67 * t_v) / (t_v + 243.5)) * rh_v * 2.1674) / (273.15 + t_v)
            abs_hum_mean = float(np.mean(ah))
        else:
            abs_hum_mean = float(SCALER_MEAN[5])

        dates = pd.to_datetime(df_wea["time"], errors="coerce").dt.date
        daily_t = pd.Series(temp).groupby(dates).mean().dropna()
        if len(daily_t) >= 2:
            temp_max_drop_24h = float(daily_t.diff().min())
        else:
            temp_max_drop_24h = float(SCALER_MEAN[6])
        return abs_hum_mean, temp_max_drop_24h
    except Exception:
        return float(SCALER_MEAN[5]), float(SCALER_MEAN[6])


# ==============================================================================
# 3. DEFINICJA FUNKCJI IMPLEMENTUJĄCEJ MODEL
# ==============================================================================
def flu_predict(year: int, region: str, infected: str, vaccinated: str, weather: str) -> list[float]:
    # 1. Bezpieczne wczytanie danych (obsługa None)
    df_inf = pd.read_csv(infected) if infected is not None else None
    df_wea = pd.read_csv(weather) if weather is not None else None

    # Fallback gdyby brakowało pliku z zachorowaniami
    if df_inf is None or len(df_inf) == 0:
        return [180.0, 220.0, 250.0, 230.0, 190.0]

    df_inf = df_inf.sort_values(["Rok", "Numer tygodnia"])
    y_dec = pd.to_numeric(df_inf["Liczba przypadków na 100k"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    weeks_dec = pd.to_numeric(df_inf["Numer tygodnia"], errors="coerce").fillna(0).to_numpy(dtype=int)

    # 2. Kalendarz ferii i świąt
    reg_key = str(region).strip().upper()
    ferie_list = FERIE_WEEKS.get(int(year), {}).get(reg_key, [])
    ferie_set = set(ferie_list)

    dec_is_ferie = np.zeros(len(y_dec), dtype=float)
    dec_is_xmas = (weeks_dec == 52).astype(float)
    fut_weeks = np.arange(1, 8, dtype=int)
    fut_is_ferie = np.array([1.0 if w in ferie_set else 0.0 for w in fut_weeks], dtype=float)
    fut_is_xmas = np.zeros(7, dtype=float)

    # 3. Prognoza bazowa SIR online (tygodnie 1..7 -> wycinek 3..7)
    sir_out = _predict_sir_online(
        dec_weekly_infections=y_dec,
        dec_is_ferie=dec_is_ferie,
        dec_is_xmas=dec_is_xmas,
        future_is_ferie=fut_is_ferie,
        future_is_xmas=fut_is_xmas,
    )
    sir_5w = np.maximum(np.asarray(sir_out["sir_pred"], dtype=float), 0.0)
    log_sir_5w = np.log1p(sir_5w)
    sir_intercept = float(sir_out["intercept"])

    # 4. Cechy do modelu BayesianRidge (dokładnie 7 cech w kolejności SCALER_MEAN / ML_COEF)
    log_inf_sum_4w = float(np.log1p(np.maximum(np.sum(y_dec), 0.0)))
    abs_hum_mean, temp_max_drop_24h = _extract_weather_features(df_wea)

    target_weeks = [3, 4, 5, 6, 7]
    ferie_part_5w = []
    for w in target_weeks:
        if len(ferie_list) >= 1 and w == ferie_list[0]:
            ferie_part_5w.append(1.0)
        elif len(ferie_list) >= 2 and w == ferie_list[1]:
            ferie_part_5w.append(2.0)
        else:
            ferie_part_5w.append(0.0)

    X_raw = np.column_stack([
        log_sir_5w,
        sir_5w,
        np.full(5, sir_intercept, dtype=float),
        np.full(5, log_inf_sum_4w, dtype=float),
        np.asarray(ferie_part_5w, dtype=float),
        np.full(5, abs_hum_mean, dtype=float),
        np.full(5, temp_max_drop_24h, dtype=float),
    ])

    X_scaled = (X_raw - SCALER_MEAN) / SCALER_SCALE
    ml_log_pred = ML_INTERCEPT + X_scaled @ ML_COEF

    # 5. Blend w log-przestrzeni i powrót do skali zachorowań na 100k
    blend_log = BLEND_W_SIR * log_sir_5w + (1.0 - BLEND_W_SIR) * ml_log_pred
    final_pred = np.maximum(np.expm1(blend_log), 0.0)
    final_pred = np.nan_to_num(final_pred, nan=150.0, posinf=1500.0, neginf=0.0)

    return [float(x) for x in final_pred]