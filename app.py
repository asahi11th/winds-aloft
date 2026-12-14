from datetime import datetime, timedelta, timezone
import glob
import io
import math
import time
import urllib.parse

import matplotlib

matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

SUPPORT_EMAIL = 'airasahi.11th@gmail.com'

# サーバーフォントの読み込み
for font_path in glob.glob('/usr/share/fonts/**/*.[o|t]tf', recursive=True):
  try:
    fm.fontManager.addfont(font_path)
  except Exception:
    pass

plt.rcParams['font.family'] = [
    'Meiryo',
    'Yu Gothic',
    'IPAGothic',
    'IPAexGothic',
    'sans-serif',
]
plt.rcParams['axes.unicode_minus'] = False

# 8地点の定義
LOCATIONS_CONFIG = [
    {
        'name': '姫路',
        'lat': 34.815,
        'lon': 134.685,
        'rect': [0.015, 0.66, 0.285, 0.28],
        'conn': (1.0, 0.2),
    },
    {
        'name': '八尾 (RJOY)',
        'lat': 34.596,
        'lon': 135.594,
        'rect': [0.357, 0.66, 0.285, 0.28],
        'conn': (0.5, 0.0),
    },
    {
        'name': '名古屋 (RJNA)',
        'lat': 35.255,
        'lon': 136.924,
        'rect': [0.700, 0.66, 0.285, 0.28],
        'conn': (0.0, 0.2),
    },
    {
        'name': '岡山 (RJOB)',
        'lat': 34.757,
        'lon': 133.918,
        'rect': [0.015, 0.33, 0.285, 0.28],
        'conn': (1.0, 0.5),
    },
    {
        'name': '和歌山',
        'lat': 34.226,
        'lon': 135.168,
        'rect': [0.700, 0.33, 0.285, 0.28],
        'conn': (0.0, 0.5),
    },
    {
        'name': '高松 (RJOT)',
        'lat': 34.214,
        'lon': 134.015,
        'rect': [0.015, 0.025, 0.285, 0.28],
        'conn': (1.0, 0.8),
    },
    {
        'name': '淡路',
        'lat': 34.341,
        'lon': 134.856,
        'rect': [0.357, 0.025, 0.285, 0.28],
        'conn': (0.5, 0.88),
    },
    {
        'name': '南紀白浜 (RJBD)',
        'lat': 33.662,
        'lon': 135.364,
        'rect': [0.700, 0.025, 0.285, 0.28],
        'conn': (0.0, 0.8),
    },
]

PRESSURE_LEVELS = [
    {'hpa': '1000', 'ft': 360},
    {'hpa': '950', 'ft': 1800},
    {'hpa': '900', 'ft': 3100},
    {'hpa': '850', 'ft': 4780},
    {'hpa': '700', 'ft': 9880},
]

TARGET_ALTITUDES = [0, 2000, 3000, 5000, 6400]
MAG_VARIATION = 8.0


# 地図データのキャッシュ（24時間有効）
@st.cache_data(ttl=86400)
def get_japan_geojson():
  url = 'https://raw.githubusercontent.com/dataofjapan/land/master/japan.geojson'
  try:
    resp = requests.get(url, timeout=5)
    if resp.status_code == 200:
      return resp.json()
  except Exception:
    pass
  return None


def calculate_isa_diff(alt_ft, temp_c):
  isa_temp = 15.0 - (alt_ft / 1000.0) * 1.98
  return round(temp_c - isa_temp)


def interpolate_angle(x_target, x_pts, deg_pts):
  rad_pts = np.radians(deg_pts)
  sin_pts = np.sin(rad_pts)
  cos_pts = np.cos(rad_pts)

  sin_interp = float(np.interp(x_target, x_pts, sin_pts))
  cos_interp = float(np.interp(x_target, x_pts, cos_pts))

  deg_interp = math.degrees(math.atan2(sin_interp, cos_interp)) % 360
  return deg_interp


# APIデータ取得を全ユーザー間で共有（1時間キャッシュ）
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_weather_data(lat, lon, model_code):
  if model_code == 'JMA':
    urls = [
        'https://api.open-meteo.com/v1/jma',
        'https://api.open-meteo.com/v1/forecast',
    ]
  elif model_code == 'GFS':
    urls = [
        'https://api.open-meteo.com/v1/gfs',
        'https://api.open-meteo.com/v1/forecast',
    ]
  elif model_code == 'ICON':
    urls = [
        'https://api.open-meteo.com/v1/dwd-icon',
        'https://api.open-meteo.com/v1/forecast',
    ]
  else:
    urls = [
        'https://api.open-meteo.com/v1/ecmwf',
        'https://api.open-meteo.com/v1/forecast',
    ]

  hourly_vars = ['temperature_2m', 'wind_speed_10m', 'wind_direction_10m']
  for p in PRESSURE_LEVELS:
    h = p['hpa']
    hourly_vars.extend([
        f'temperature_{h}hPa',
        f'wind_speed_{h}hPa',
        f'wind_direction_{h}hPa',
    ])

  errors = []
  for url in urls:
    params = {
        'latitude': lat,
        'longitude': lon,
        'hourly': ','.join(hourly_vars),
        'wind_speed_unit': 'kn',
        'timezone': 'Asia/Tokyo',
    }
    for attempt in range(2):
      try:
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get('error'):
          raise RuntimeError(data.get('reason', 'API error response'))
        return data
      except Exception as e:
        errors.append(f'{url} (試行{attempt + 1}): {type(e).__name__}: {e}')
        time.sleep(0.5 * (attempt + 1))

  raise RuntimeError(' / '.join(errors))


def get_raw_var_value(hourly_dict, var_prefix, hpa_str, idx):
  target_key = f'{var_prefix}_{hpa_str}hPa'.lower()
  for k, v in hourly_dict.items():
    if k.lower() == target_key:
      if idx < len(v) and v[idx] is not None:
        return float(v[idx])
  return None


def process_location_data(data_json, target_datetime):
  hourly = data_json.get('hourly', {})
  time_list = hourly.get('time', [])
  if not time_list:
    raise ValueError('データなし')

  times = pd.to_datetime(time_list)
  target_dt = pd.to_datetime(target_datetime)
  idx = abs(times - target_dt).argmin()

  sfc_temp = hourly.get('temperature_2m', [15.0])[idx]
  if sfc_temp is None:
    sfc_temp = 15.0
  sfc_ws = hourly.get('wind_speed_10m', [0.0])[idx]
  if sfc_ws is None:
    sfc_ws = 0.0
  sfc_wd = hourly.get('wind_direction_10m', [0.0])[idx]
  if sfc_wd is None:
    sfc_wd = 0.0

  upper_data_points = []
  for p in PRESSURE_LEVELS:
    h = p['hpa']
    alt_ft = float(p['ft'])

    t_val = get_raw_var_value(hourly, 'temperature', h, idx)
    ws_val = get_raw_var_value(hourly, 'wind_speed', h, idx)
    wd_val = get_raw_var_value(hourly, 'wind_direction', h, idx)

    if t_val is not None and ws_val is not None and wd_val is not None:
      upper_data_points.append((alt_ft, t_val, ws_val, wd_val))

  upper_data_points.sort(key=lambda x: x[0])

  upper_alts = [p[0] for p in upper_data_points]
  upper_temps = [p[1] for p in upper_data_points]
  upper_ws = [p[2] for p in upper_data_points]
  upper_wd = [p[3] for p in upper_data_points]

  rows = []
  for target_alt in TARGET_ALTITUDES:
    if target_alt == 0:
      t_interp = sfc_temp
      ws_interp = sfc_ws
      wd_true = sfc_wd
    else:
      t_interp = float(np.interp(target_alt, upper_alts, upper_temps))
      ws_interp = float(np.interp(target_alt, upper_alts, upper_ws))
      wd_true = interpolate_angle(target_alt, upper_alts, upper_wd)

    wd_mag = (wd_true + MAG_VARIATION) % 360
    wd_mag_rounded = int(round(wd_mag))

    wd_mag_str = (
        '360'
        if wd_mag_rounded in (0, 360)
        else f'{wd_mag_rounded:03d}'
    )
    isa_diff = calculate_isa_diff(target_alt, t_interp)
    temp_rounded = int(round(t_interp))

    rows.append([
        f'{target_alt}',
        f'{temp_rounded}',
