"""Build the Lab 4 data set: semi-synthetic daily national electricity demand.

The drivers are real or realistic, the demand is synthetic with a *known* data-generating
process (DGP), so that the explanations produced in the lab can be checked against the truth.

- Weather: observed daily weather in De Bilt (NL), from the Open-Meteo historical archive
  (ERA5 reanalysis). Downloaded once and cached in `raw/open_meteo_debilt_daily.csv`.
- Daylight hours: astronomical day length in De Bilt (same source).
- Calendar: weekends and Dutch public holidays.
- Industrial production, electricity price, population: synthetic.

Outputs (in this folder):
- `demand.pkl`: the data set the students use (features + `demand_gwh`). It contains one
  planted data-quality problem (a temperature sensor outage logged as 0 degC, see OUTAGE).

The true DGP is `true_terms` / `true_demand` below, imported by the notebook in Part 7
("ground truth"). Students should not read this file before then.

Run from the lab folder: `python data/make_data.py` (needs network only if the cache is missing).
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

HERE = Path(__file__).parent
RAW = HERE / 'raw' / 'open_meteo_debilt_daily.csv'
START, END = '2016-01-01', '2023-12-31'
SEED = 42
NOISE_SD = 3.0                              # GWh/day, irreducible noise
OUTAGE = slice('2019-07-01', '2019-07-21')  # temperature logger outage, coded as 0.0
FEATURES = ['temperature', 'daylight_hours', 'wind_speed', 'is_weekend', 'is_holiday',
            'industrial_production', 'electricity_price', 'population']


def load_weather():
    if not RAW.exists():
        url = ('https://archive-api.open-meteo.com/v1/archive?latitude=52.10&longitude=5.18'
               f'&start_date={START}&end_date={END}'
               '&daily=temperature_2m_mean,wind_speed_10m_mean,daylight_duration'
               '&wind_speed_unit=ms&timezone=Europe%2FAmsterdam')
        daily = json.loads(urllib.request.urlopen(url, timeout=120).read())['daily']
        RAW.parent.mkdir(exist_ok=True)
        pd.DataFrame(daily).to_csv(RAW, index=False)
    w = pd.read_csv(RAW, parse_dates=['time'], index_col='time')
    return pd.DataFrame({
        'temperature': w['temperature_2m_mean'],                 # degC
        'daylight_hours': (w['daylight_duration'] / 3600).round(2),
        'wind_speed': w['wind_speed_10m_mean'],                  # m/s
    }).rename_axis('date')


def dutch_holidays(years):
    days = []
    for y in years:
        e = pd.Timestamp(easter(y))
        kingsday = pd.Timestamp(y, 4, 27)
        if kingsday.dayofweek == 6:          # moved to Saturday when on a Sunday
            kingsday -= pd.Timedelta(days=1)
        days += [pd.Timestamp(y, 1, 1), e - pd.Timedelta(days=2), e, e + pd.Timedelta(days=1),
                 kingsday, pd.Timestamp(y, 5, 5), e + pd.Timedelta(days=39),
                 e + pd.Timedelta(days=49), e + pd.Timedelta(days=50),
                 pd.Timestamp(y, 12, 25), pd.Timestamp(y, 12, 26)]
    return pd.DatetimeIndex(days)


def true_terms(X):
    """The KNOWN data-generating process: contribution of each term to daily demand (GWh/day).

    `X` holds the features of `demand.pkl`; demand = sum of the terms + noise (sd NOISE_SD).
    """
    hdd = np.maximum(16 - X['temperature'], 0)          # heating degree-days
    cdd = np.maximum(X['temperature'] - 21, 0)          # cooling degree-days
    darkness = np.maximum(12 - X['daylight_hours'], 0)  # hours of daylight short of 12
    workday = (1 - X['is_weekend']) * (1 - X['is_holiday'])
    return pd.DataFrame({
        'constant': 25.0,
        'population': 5.5 * X['population'],
        'heating': 2.6 * hdd,
        'cooling': 3.4 * cdd,
        'dark_winter': 0.9 * hdd * darkness,                    # temperature x daylight
        'dark_winter_workday': 0.8 * hdd * darkness * workday,  # offices and schools
        'weekend': -14.0 * X['is_weekend'],
        'holiday': -17.0 * X['is_holiday'],
        'daylight': -1.1 * X['daylight_hours'],
        'industrial_production': 0.55 * X['industrial_production'],
        'electricity_price': -0.06 * X['electricity_price'],
        'wind_speed': 0.0 * X['wind_speed'],                    # correlated with demand, no effect
    }, index=X.index)


def true_demand(X):
    """Expected demand (without noise) under the true DGP; works on a DataFrame or an array."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=FEATURES)
    return true_terms(X).sum(axis=1).values


def make_dataset():
    rng = np.random.default_rng(SEED)
    w = load_weather().loc[START:END]
    dates = w.index
    n = len(dates)
    t = np.arange(n)
    season = -np.cos(2 * np.pi * (dates.dayofyear.values - 15) / 365.25)  # -1 mid-Jan, +1 mid-Jul

    temperature = w['temperature'].values
    daylight_hours = w['daylight_hours'].values
    wind_speed = w['wind_speed'].values
    is_weekend = (dates.dayofweek >= 5).astype(int)
    is_holiday = dates.isin(dutch_holidays(range(dates.year[0], dates.year[-1] + 1))).astype(int)

    industrial_production = (
        100
        + 0.004 * t                                    # slow growth
        + 4 * np.sin(2 * np.pi * t / (365.25 * 3.5))   # business cycle
        + rng.normal(0, 1.5, n)
    )
    # price: merit-order effect (wind pushes price down), seasonal, 2022-style spike
    spike = 45 * np.exp(-0.5 * ((t - int(n * 0.83)) / 90) ** 2)
    electricity_price = np.clip(
        50 - 2.2 * wind_speed + 6 * (-season) + spike + rng.normal(0, 6, n), 5, None
    )
    population = 17.0 + 0.11 * (t / 365.25)            # millions

    df = pd.DataFrame({
        'temperature': temperature,
        'daylight_hours': daylight_hours,
        'wind_speed': wind_speed.round(2),
        'is_weekend': is_weekend,
        'is_holiday': is_holiday,
        'industrial_production': industrial_production.round(2),
        'electricity_price': electricity_price.round(2),
        'population': population.round(4),
    }, index=dates)
    terms = true_terms(df)
    terms['noise'] = rng.normal(0, NOISE_SD, n)
    demand = terms.sum(axis=1)

    df['demand_gwh'] = demand.round(2)
    df.loc[OUTAGE, 'temperature'] = 0.0               # planted data-quality problem
    return df, terms


if __name__ == '__main__':
    df, terms = make_dataset()
    df.to_pickle(HERE / 'demand.pkl')
    print(df.describe().T.round(2))
