"""Feature engineering for regional influenza forecasting.

Extracts epidemiological momentum, age-stratified vaccination rates (per 100k),
thermodynamic weather features (absolute humidity, heated indoor RH, 24h temperature drops),
and official Polish winter school holiday schedules.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Population by voivodeship (Statistics Poland / GUS)
POPULATION = {
    "DOLNOŚLĄSKIE": 2_851_302,
    "KUJAWSKO-POMORSKIE": 1_965_028,
    "LUBELSKIE": 1_972_597,
    "LUBUSKIE": 960_492,
    "ŁÓDZKIE": 2_319_537,
    "MAŁOPOLSKIE": 3_428_677,
    "MAZOWIECKIE": 5_502_043,
    "OPOLSKIE": 919_766,
    "PODKARPACKIE": 2_048_249,
    "PODLASKIE": 1_123_559,
    "POMORSKIE": 2_356_394,
    "ŚLĄSKIE": 4_246_702,
    "ŚWIĘTOKRZYSKIE": 1_141_621,
    "WARMIŃSKO-MAZURSKIE": 1_334_345,
    "WIELKOPOLSKIE": 3_465_649,
    "ZACHODNIOPOMORSKIE": 1_606_997,
}

# Official Polish winter school holiday dates converted to ISO weeks
FERIE_WEEKS = {
    2025: {
        "KUJAWSKO-POMORSKIE": (4, 5), "LUBUSKIE": (4, 5), "MAŁOPOLSKIE": (4, 5),
        "ŚWIĘTOKRZYSKIE": (4, 5), "WIELKOPOLSKIE": (4, 5),
        "PODLASKIE": (5, 6), "WARMIŃSKO-MAZURSKIE": (5, 6),
        "DOLNOŚLĄSKIE": (6, 7), "MAZOWIECKIE": (6, 7), "OPOLSKIE": (6, 7), "ZACHODNIOPOMORSKIE": (6, 7),
        "LUBELSKIE": (8, 9), "ŁÓDZKIE": (8, 9), "PODKARPACKIE": (8, 9), "POMORSKIE": (8, 9), "ŚLĄSKIE": (8, 9),
    },
    2026: {
        "MAZOWIECKIE": (4, 5), "POMORSKIE": (4, 5), "PODLASKIE": (4, 5),
        "ŚWIĘTOKRZYSKIE": (4, 5), "WARMIŃSKO-MAZURSKIE": (4, 5),
        "DOLNOŚLĄSKIE": (6, 7), "KUJAWSKO-POMORSKIE": (6, 7), "ŁÓDZKIE": (6, 7),
        "ZACHODNIOPOMORSKIE": (6, 7), "MAŁOPOLSKIE": (6, 7), "OPOLSKIE": (6, 7),
        "PODKARPACKIE": (8, 9), "LUBELSKIE": (8, 9), "WIELKOPOLSKIE": (8, 9), "LUBUSKIE": (8, 9), "ŚLĄSKIE": (8, 9),
    },
    2027: {
        "DOLNOŚLĄSKIE": (3, 4), "ŁÓDZKIE": (3, 4), "OPOLSKIE": (3, 4),
        "PODKARPACKIE": (3, 4), "PODLASKIE": (3, 4), "ŚLĄSKIE": (3, 4),
        "LUBELSKIE": (5, 6), "MAZOWIECKIE": (5, 6), "POMORSKIE": (5, 6), "ŚWIĘTOKRZYSKIE": (5, 6),
        "KUJAWSKO-POMORSKIE": (7, 8), "LUBUSKIE": (7, 8), "MAŁOPOLSKIE": (7, 8),
        "WARMIŃSKO-MAZURSKIE": (7, 8), "WIELKOPOLSKIE": (7, 8), "ZACHODNIOPOMORSKIE": (7, 8),
    },
}

SMALL_CHILDREN = {"0-4"}
YOUTH = {"5-9", "10-14", "15-19"}
YOUNG_ADULTS = {"20-24", "25-29", "30-34", "35-39", "20-39"}
SENIORS = {"65-69", "70-74", "75-79", "80-84", "85+"}


def extract_features(
    df_inf: pd.DataFrame | None,
    df_vax: pd.DataFrame | None,
    df_weather: pd.DataFrame | None,
    region: str,
) -> dict[str, float]:
    """Extract epidemiological, vaccination, and meteorological features for a single region-season."""
    region = region.strip().upper()
    pop = POPULATION[region]
    feats: dict[str, float] = {}

    # 1. Epidemiological momentum features (last 4 ISO weeks of prior year)
    if df_inf is not None and len(df_inf) > 0:
        w_col = "week" if "week" in df_inf.columns else "Numer tygodnia"
        c_col = "cases_per_100k" if "cases_per_100k" in df_inf.columns else "Liczba przypadków na 100k"

        vals = df_inf.sort_values(w_col)[c_col].to_numpy(dtype=float)
        v_first = vals[0]
        v_pre_xmas = vals[-2] if len(vals) >= 2 else vals[-1]
        v_last = vals[-1]

        feats["log_inf_pre_xmas"] = float(np.log1p(max(v_pre_xmas, 0.0)))
        feats["log_inf_last"] = float(np.log1p(max(v_last, 0.0)))
        feats["christmas_dip"] = float((v_last + 0.1) / (v_pre_xmas + 0.1))
        feats["inf_growth_pre_xmas"] = float(np.log((v_pre_xmas + 0.5) / (v_first + 0.5)))
        feats["log_inf_sum_4w"] = float(np.log1p(max(np.sum(vals), 0.0)))

        if len(vals) >= 3:
            g1 = np.log((vals[1] + 0.5) / (vals[0] + 0.5))
            g2 = np.log((vals[2] + 0.5) / (vals[1] + 0.5))
            feats["inf_accel"] = float(g2 - g1)
            feats["log_inf_debiased_last"] = float(np.log1p(max(v_pre_xmas, 0.0)) + np.clip(g2, -0.5, 0.8))
        else:
            feats["inf_accel"] = 0.0
            feats["log_inf_debiased_last"] = feats["log_inf_pre_xmas"]
    else:
        for k in (
            "log_inf_pre_xmas", "log_inf_last", "christmas_dip",
            "inf_growth_pre_xmas", "log_inf_sum_4w", "inf_accel", "log_inf_debiased_last",
        ):
            feats[k] = np.nan

    # 2. Age-stratified vaccination rates (Aug–Nov, per 100k population)
    if df_vax is not None and len(df_vax) > 0:
        v_col = "vaccinated_count" if "vaccinated_count" in df_vax.columns else "Liczba zaszczepionych"
        a_col = "age_group" if "age_group" in df_vax.columns else "Kategoria wiekowa"

        scale = 100_000.0 / pop
        age_series = df_vax[a_col].astype(str).str.strip()
        feats["vax_total_per_100k"] = float(df_vax[v_col].sum() * scale)
        feats["vax_0_4_per_100k"] = float(df_vax.loc[age_series.isin(SMALL_CHILDREN), v_col].sum() * scale)
        feats["vax_5_19_per_100k"] = float(df_vax.loc[age_series.isin(YOUTH), v_col].sum() * scale)
        feats["vax_20_39_per_100k"] = float(df_vax.loc[age_series.isin(YOUNG_ADULTS), v_col].sum() * scale)
        feats["vax_65plus_per_100k"] = float(df_vax.loc[age_series.isin(SENIORS), v_col].sum() * scale)
    else:
        for k in (
            "vax_total_per_100k", "vax_0_4_per_100k", "vax_5_19_per_100k",
            "vax_20_39_per_100k", "vax_65plus_per_100k",
        ):
            feats[k] = np.nan

    # 3. Meteorological & thermodynamic features (December hourly weather)
    if df_weather is not None and len(df_weather) > 0:
        t_col = next(c for c in ("temp_c", "temperature_2m (°C)", "temperature_2m") if c in df_weather.columns)
        h_col = next(c for c in ("rel_humidity_pct", "relative_humidity_2m (%)", "relative_humidity_2m") if c in df_weather.columns)

        if "time" in df_weather.columns:
            df_weather = df_weather.sort_values("time")

        temp = df_weather[t_col].to_numpy(dtype=float)
        rh = df_weather[h_col].to_numpy(dtype=float)

        e_sat_out = 6.112 * np.exp((17.67 * temp) / (temp + 243.5))
        e_actual = e_sat_out * (rh / 100.0)

        # Absolute humidity [g/m^3] and indoor RH [%] assuming heating to 22°C
        abs_hum = (e_actual * 216.74) / (273.15 + temp)
        e_sat_22c = 6.112 * np.exp((17.67 * 22.0) / (22.0 + 243.5))
        indoor_rh = np.clip(100.0 * e_actual / e_sat_22c, 0.0, 100.0)

        n_days = len(temp) // 24
        if n_days >= 2:
            daily_temp = np.nanmean(temp[: n_days * 24].reshape(n_days, 24), axis=1)
            daily_diff = np.diff(daily_temp)
            temp_max_drop = float(np.nanmin(daily_diff))
            temp_shift_share = float(np.nanmean(np.abs(daily_diff) >= 4.0))
        else:
            temp_max_drop = 0.0
            temp_shift_share = 0.0

        feats["temp_mean"] = float(np.nanmean(temp))
        feats["temp_below_0_share"] = float(np.nanmean(temp < 0.0))
        feats["temp_0_4_share"] = float(np.nanmean((temp >= 0.0) & (temp <= 4.0)))
        feats["abs_hum_mean"] = float(np.nanmean(abs_hum))
        feats["indoor_rh_mean"] = float(np.nanmean(indoor_rh))
        feats["temp_max_drop_24h"] = temp_max_drop
        feats["temp_shift_days_share"] = temp_shift_share
    else:
        for k in (
            "temp_mean", "temp_below_0_share", "temp_0_4_share",
            "abs_hum_mean", "indoor_rh_mean", "temp_max_drop_24h", "temp_shift_days_share",
        ):
            feats[k] = np.nan

    return feats


def get_ferie_features(year: int, region: str, week: int) -> dict[str, int]:
    """Return winter school holiday indicator features for a given ISO week."""
    fw = FERIE_WEEKS.get(year, {}).get(region.strip().upper())
    if not fw:
        return {"is_ferie": 0, "ferie_part": 0, "post_ferie": 0}

    w1, w2 = fw
    return {
        "is_ferie": int(week in fw),
        "ferie_part": 1 if week == w1 else (2 if week == w2 else 0),
        "post_ferie": int(week == w2 + 1),
    }


def build_training_dataset(data_dir: Path) -> pd.DataFrame:
    """Build the 160-row training feature table (2025 & 2026 seasons, 16 regions x 5 weeks)."""
    df_inf = pd.read_csv(data_dir / "infected_full.csv")
    df_vax = pd.read_csv(data_dir / "vaccinated_full.csv")
    df_wh = pd.read_csv(data_dir / "weather_hourly_full.csv", parse_dates=["time", "date"])
    df_wh["iso_year"] = df_wh["date"].dt.isocalendar().year.astype(int)

    rows = []
    for target_year in [2025, 2026]:
        input_year = target_year - 1
        for reg in POPULATION.keys():
            sub_inf = df_inf[(df_inf["year"] == input_year) & (df_inf["region"] == reg) & (df_inf["is_input"] == 1)]
            sub_vax = df_vax[(df_vax["year"] == input_year) & (df_vax["region"] == reg) & (df_vax["is_input"] == 1)]
            sub_w = df_wh[(df_wh["iso_year"] == input_year) & (df_wh["region"] == reg) & (df_wh["is_input"] == 1)]

            base_feats = extract_features(sub_inf, sub_vax, sub_w, reg)
            targets = df_inf[(df_inf["year"] == target_year) & (df_inf["region"] == reg) & (df_inf["is_target"] == 1)]

            for _, t_row in targets.iterrows():
                w = int(t_row["week"])
                row = {"year": target_year, "region": reg, "target_week": w}
                row.update(base_feats)
                row.update(get_ferie_features(target_year, reg, w))
                row["target"] = float(t_row["cases_per_100k"])
                row["log_target"] = float(np.log1p(max(row["target"], 0.0)))
                rows.append(row)

    df_train = pd.DataFrame(rows)
    out_path = data_dir / "train_features.csv"
    df_train.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved {out_path}: shape={df_train.shape}, NaNs={df_train.isna().sum().sum()}")
    return df_train


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    build_training_dataset(project_root / "Data")