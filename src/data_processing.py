"""Data acquisition and preprocessing pipeline for Polish influenza forecasting.

Downloads epidemiological data (cases and vaccinations) from e-Zdrowie
and historical hourly/daily weather data from Open-Meteo for all 16 Polish voivodeships.
"""

from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

EZDROWIE_URL = "https://ezdrowie.gov.pl/pobierz/14553"

REGIONS = {
    "DOLNOŚLĄSKIE": "Wrocław",
    "KUJAWSKO-POMORSKIE": "Toruń",
    "LUBELSKIE": "Lublin",
    "LUBUSKIE": "Zielona Góra",
    "ŁÓDZKIE": "Łódź",
    "MAŁOPOLSKIE": "Kraków",
    "MAZOWIECKIE": "Warszawa",
    "OPOLSKIE": "Opole",
    "PODKARPACKIE": "Rzeszów",
    "PODLASKIE": "Białystok",
    "POMORSKIE": "Gdańsk",
    "ŚLĄSKIE": "Katowice",
    "ŚWIĘTOKRZYSKIE": "Kielce",
    "WARMIŃSKO-MAZURSKIE": "Olsztyn",
    "WIELKOPOLSKIE": "Poznań",
    "ZACHODNIOPOMORSKIE": "Szczecin",
}


def download_medical_data(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download and parse influenza cases and vaccination tables from e-Zdrowie."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = out_dir / "ezdrowie_raport.xlsx"

    print("Downloading epidemiological report from e-Zdrowie...")
    resp = requests.get(EZDROWIE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    resp.raise_for_status()
    xlsx_path.write_bytes(resp.content)

    xls = pd.ExcelFile(xlsx_path)

    # Weekly influenza cases (Table 3)
    df_inf = pd.read_excel(xls, sheet_name="Tabela 3", skiprows=5)
    df_inf = df_inf[df_inf["Choroba"].astype(str).str.strip() == "Grypa"].copy()
    df_inf["Województwo"] = df_inf["Województwo"].astype(str).str.strip().str.upper()

    df_inf = (
        df_inf.rename(columns={
            "Rok": "year",
            "Numer tygodnia": "week",
            "Województwo": "region",
            "Liczba przypadków na 100k": "cases_per_100k",
        })[["year", "week", "region", "cases_per_100k"]]
        .sort_values(["region", "year", "week"])
        .reset_index(drop=True)
    )

    last_week_by_year = {
        int(y): date(int(y), 12, 28).isocalendar().week for y in df_inf["year"].unique()
    }
    df_inf["is_input"] = df_inf.apply(
        lambda r: int(r["week"] >= last_week_by_year[int(r["year"])] - 3), axis=1
    )
    df_inf["is_target"] = df_inf["week"].isin([3, 4, 5, 6, 7]).astype(int)

    valid_regions = set(df_inf["region"].unique())

    # Vaccinations (Table 5)
    df_vax = pd.read_excel(xls, sheet_name="Tabela 5", skiprows=5)
    df_vax = df_vax[df_vax["Choroba"].astype(str).str.strip() == "Grypa"].copy()
    df_vax["Województwo"] = df_vax["Województwo"].astype(str).str.strip().str.upper()
    df_vax = df_vax[df_vax["Województwo"].isin(valid_regions)].copy()

    df_vax["Miesiąc"] = pd.to_datetime(df_vax["Miesiąc"])
    df_vax["year"] = df_vax["Miesiąc"].dt.year
    df_vax["month"] = df_vax["Miesiąc"].dt.month

    df_vax = (
        df_vax.rename(columns={
            "Sezon": "season",
            "Miesiąc": "month_date",
            "Kategoria wiekowa": "age_group",
            "Województwo": "region",
            "Płeć": "sex",
            "Liczba zaszczepionych": "vaccinated_count",
        })[["season", "year", "month", "month_date", "region", "age_group", "sex", "vaccinated_count"]]
        .sort_values(["region", "year", "month", "age_group", "sex"])
        .reset_index(drop=True)
    )
    df_vax["is_input"] = df_vax["month"].isin([8, 9, 10, 11]).astype(int)

    df_vax_monthly = (
        df_vax.groupby(["season", "year", "month", "region", "is_input"], as_index=False)["vaccinated_count"]
        .sum()
        .sort_values(["region", "year", "month"])
        .reset_index(drop=True)
    )

    df_inf.to_csv(out_dir / "infected_full.csv", index=False, encoding="utf-8")
    df_vax.to_csv(out_dir / "vaccinated_full.csv", index=False, encoding="utf-8")
    df_vax_monthly.to_csv(out_dir / "vaccinated_monthly.csv", index=False, encoding="utf-8")
    print(f"Saved medical data: infected={df_inf.shape}, vaccinated_monthly={df_vax_monthly.shape}")

    return df_inf, df_vax, df_vax_monthly


def build_region_geography(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch voivodeship capital coordinates and compute the Haversine distance matrix."""
    rows = []
    for region, city in REGIONS.items():
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "pl", "format": "json"},
            timeout=10,
        )
        resp.raise_for_status()
        res = resp.json()["results"][0]
        rows.append({
            "region": region,
            "city": city,
            "lat": float(res["latitude"]),
            "lon": float(res["longitude"]),
        })
        time.sleep(0.2)

    df_coords = pd.DataFrame(rows).sort_values("region").reset_index(drop=True)

    lat_rad = np.radians(df_coords["lat"].to_numpy())[:, None]
    lon_rad = np.radians(df_coords["lon"].to_numpy())[:, None]
    dlat = lat_rad - lat_rad.T
    dlon = lon_rad - lon_rad.T
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_rad) * np.cos(lat_rad.T) * np.sin(dlon / 2) ** 2
    dist_km = 2 * 6371.0 * np.arcsin(np.sqrt(a))

    df_dist = pd.DataFrame(dist_km, index=df_coords["region"], columns=df_coords["region"]).round(2)
    df_coords.to_csv(out_dir / "region_coords.csv", index=False, encoding="utf-8")
    df_dist.to_csv(out_dir / "region_distances_km.csv", encoding="utf-8")
    print(f"Saved geography data: coords={df_coords.shape}, distances={df_dist.shape}")

    return df_coords, df_dist


def download_weather_data(
    df_inf: pd.DataFrame, df_coords: pd.DataFrame, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download historical hourly weather data from Open-Meteo and aggregate daily."""
    first_row = df_inf.sort_values(["year", "week"]).iloc[0]
    last_row = df_inf.sort_values(["year", "week"]).iloc[-1]

    weather_start = datetime.strptime(
        f"{int(first_row['year'])}-W{int(first_row['week']):02d}-1", "%G-W%V-%u"
    ).strftime("%Y-%m-%d")
    end_dt = datetime.strptime(
        f"{int(last_row['year'])}-W{int(last_row['week']):02d}-7", "%G-W%V-%u"
    ).date()

    # Open-Meteo archive has an approximate 2-day lag
    weather_end = min(end_dt, date.today() - timedelta(days=2)).strftime("%Y-%m-%d")
    print(f"Fetching weather data for {weather_start} .. {weather_end}")

    hourly_parts = []
    for _, row in df_coords.iterrows():
        print(f"  -> {row['region']} ({row['city']})")
        resp = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": row["lat"],
                "longitude": row["lon"],
                "start_date": weather_start,
                "end_date": weather_end,
                "hourly": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code",
                "timezone": "auto",
                "format": "csv",
            },
            timeout=30,
        )
        resp.raise_for_status()
        df_w = pd.read_csv(StringIO(resp.text), skiprows=3)
        df_w["region"] = row["region"]
        hourly_parts.append(df_w)
        time.sleep(0.6)

    df_weather_hourly = pd.concat(hourly_parts, ignore_index=True).rename(columns={
        "temperature_2m (°C)": "temp_c",
        "relative_humidity_2m (%)": "rel_humidity_pct",
        "apparent_temperature (°C)": "apparent_temp_c",
        "precipitation (mm)": "precip_mm",
        "weather_code (wmo code)": "weather_code",
    })
    df_weather_hourly["time"] = pd.to_datetime(df_weather_hourly["time"])
    df_weather_hourly["date"] = df_weather_hourly["time"].dt.floor("D")

    is_input = pd.Series(False, index=df_weather_hourly.index)
    for y in sorted(df_weather_hourly["date"].dt.year.unique()):
        last_w = date(int(y), 12, 28).isocalendar().week
        d_start = pd.Timestamp(datetime.strptime(f"{y}-W{last_w - 3}-1", "%G-W%V-%u"))
        d_end = pd.Timestamp(datetime.strptime(f"{y}-W{last_w}-7", "%G-W%V-%u"))
        is_input |= (df_weather_hourly["date"] >= d_start) & (df_weather_hourly["date"] <= d_end)
    df_weather_hourly["is_input"] = is_input.astype(int)

    df_weather_daily = (
        df_weather_hourly.groupby(["region", "date", "is_input"], as_index=False)
        .agg(
            temp_mean=("temp_c", "mean"),
            temp_min=("temp_c", "min"),
            temp_max=("temp_c", "max"),
            humidity_mean=("rel_humidity_pct", "mean"),
            apparent_temp_mean=("apparent_temp_c", "mean"),
            precip_sum=("precip_mm", "sum"),
        )
        .sort_values(["region", "date"])
        .reset_index(drop=True)
    )
    iso = df_weather_daily["date"].dt.isocalendar()
    df_weather_daily["year"] = iso.year.astype(int)
    df_weather_daily["week"] = iso.week.astype(int)

    df_weather_hourly.to_csv(out_dir / "weather_hourly_full.csv", index=False, encoding="utf-8")
    df_weather_daily.to_csv(out_dir / "weather_daily_full.csv", index=False, encoding="utf-8")
    print(f"Saved weather data: hourly={df_weather_hourly.shape}, daily={df_weather_daily.shape}")

    return df_weather_hourly, df_weather_daily


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "Data"
    df_inf, _, _ = download_medical_data(out_dir)
    df_coords, _ = build_region_geography(out_dir)
    download_weather_data(df_inf, df_coords, out_dir)


if __name__ == "__main__":
    main()