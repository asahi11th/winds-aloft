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

# ★問い合わせ先メールアドレス（ご自身のアドレスに変更してください）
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
        f'{wd_mag_str}M / {int(round(ws_interp)):02d}',
        f'{isa_diff:+d}',
    ])

  return rows


def generate_map_figure(
    all_location_data, geojson_data, target_datetime, model_code
):
  fig = plt.figure(figsize=(16, 11), dpi=150, facecolor='white')

  model_display_names = {
      'ECMWF': 'ECMWF (IFS)',
      'JMA': 'JMA (GSM)',
      'GFS': 'GFS (NOAA)',
      'ICON': 'ICON (DWD)',
  }
  model_name = model_display_names.get(model_code, model_code)

  dt_str = target_datetime.strftime('%Y年%m月%d日 %H:00 JST')
  fig.suptitle(
      f'出発時刻の予想風 （ {dt_str} / モデル: {model_name}）',
      fontsize=16,
      fontweight='bold',
      color='#1A365D',
      y=0.97,
  )

  ax_map = fig.add_axes([0.27, 0.20, 0.46, 0.54])
  ax_map.set_aspect('equal')
  ax_map.axis('off')
  ax_map.set_xlim(133.0, 137.5)
  ax_map.set_ylim(33.2, 35.8)
  ax_map.set_facecolor('#D4E6F1')

  if geojson_data:
    for feature in geojson_data.get('features', []):
      geom = feature.get('geometry', {})
      gtype = geom.get('type')
      coords = geom.get('coordinates', [])

      if gtype == 'Polygon':
        for poly in coords:
          pts = np.array(poly)
          ax_map.fill(
              pts[:, 0],
              pts[:, 1],
              facecolor='#E2EFDA',
              edgecolor='#548235',
              linewidth=0.6,
              zorder=2,
          )
      elif gtype == 'MultiPolygon':
        for mpoly in coords:
          for poly in mpoly:
            pts = np.array(poly)
            ax_map.fill(
                pts[:, 0],
                pts[:, 1],
                facecolor='#E2EFDA',
                edgecolor='#548235',
                linewidth=0.6,
                zorder=2,
            )

  for loc in LOCATIONS_CONFIG:
    name = loc['name']
    lat, lon = loc['lat'], loc['lon']
    table_data = all_location_data.get(name, [])

    if not table_data:
      table_data = [
          [f'{alt}', '---', '---', '---'] for alt in TARGET_ALTITUDES
      ]

    is_airport = 'RJ' in name or '空港' in name
    if is_airport:
      ax_map.scatter(
          lon, lat, marker='$✈$', s=130, color='#C0392B', zorder=5
      )
    else:
      ax_map.scatter(
          lon,
          lat,
          color='#555555',
          s=55,
          zorder=5,
          edgecolors='white',
          linewidths=1.0,
      )

    rect = loc['rect']
    ax_table = fig.add_axes(rect, facecolor='white')
    ax_table.axis('off')

    ax_table.text(
        0.0,
        0.91,
        name,
        fontsize=15,
        fontweight='bold',
        color='#1A365D',
        transform=ax_table.transAxes,
        va='bottom',
        fontfamily=['Meiryo', 'Yu Gothic', 'IPAGothic', 'sans-serif'],
    )

    col_labels = ['高度(ft)', '気温(℃)', '風', 'ISA差']
    col_widths = [0.22, 0.20, 0.38, 0.20]

    table = ax_table.table(
        cellText=table_data,
        colLabels=col_labels,
        colWidths=col_widths,
        cellLoc='center',
        loc='lower center',
        bbox=[0.0, 0.0, 1.0, 0.88],
    )

    for (r, c), cell in table.get_celld().items():
      cell.set_linewidth(0.8)
      cell.set_edgecolor('#1A5276')
      txt = cell.get_text()
      txt.set_clip_on(False)

      if r == 0:
        cell.set_facecolor('#2B6CB0')
        txt.set_color('white')
        txt.set_fontsize(12.5)
        txt.set_weight('bold')
        txt.set_fontfamily(['Meiryo', 'Yu Gothic', 'IPAGothic', 'sans-serif'])
      else:
        cell.set_facecolor('#FFFFFF' if r % 2 == 1 else '#EDF2F7')
        txt.set_color('#000000')
        txt.set_fontsize(13.0)
        txt.set_weight('bold')
        txt.set_fontfamily(['DejaVu Sans', 'Arial', 'sans-serif'])

    conn_x, conn_y = loc['conn']
    con = mpatches.ConnectionPatch(
        xyA=(conn_x, conn_y),
        coordsA=ax_table.transAxes,
        xyB=(lon, lat),
        coordsB=ax_map.transData,
        arrowstyle='-',
        color='#2B6CB0',
        linewidth=1.2,
        zorder=4,
    )
    fig.add_artist(con)

  source_dict = {
      'ECMWF': 'ECMWF (IFS Model)',
      'JMA': 'JMA (GSM Model)',
      'GFS': 'NOAA (GFS Model)',
  }
  source_label = source_dict.get(model_code, model_code)

  fig.text(
      0.985,
      0.005,
      f'Data Source: {source_label} via Open-Meteo',
      fontsize=8.0,
      color='#4A5568',
      ha='right',
      va='bottom',
      style='italic',
  )

  return fig


# 滑走路上を加速・離陸するアニメーション生成HTML関数
def render_runway_html(progress_pct, is_takeoff=False):
  if is_takeoff:
    plane_x, plane_y, plane_rotate = 260, -18, -20
  else:
    plane_x = int((progress_pct / 100) * 220)
    plane_y, plane_rotate = 0, 0

  return f"""
    <style>
    .runway-container {{ position: relative; width: 100%; max-width: 320px; height: 48px; background-color: #f0f4f8; border-radius: 8px; overflow: hidden; margin: 8px 0; border: 1px solid #cbd5e1; }}
    .runway-line {{ position: absolute; bottom: 12px; left: 0; width: 100%; height: 2px; border-top: 2px dashed #94a3b8; }}
    .plane-icon {{ position: absolute; font-size: 20px; line-height: 1; left: 12px; bottom: 10px; transform: translate3d({plane_x}px, {plane_y}px, 0) rotate({plane_rotate}deg); transition: transform 0.25s ease-out; will-change: transform; z-index: 10; }}
    </style>
    <div class="runway-container">
        <div class="runway-line"></div>
        <div class="plane-icon">🛫</div>
    </div>
    """


def build_mailto_link(
    email_to,
    model_code,
    target_datetime,
    error_detail='',
    reported_at='',
):
  subject = f'[Winds Aloft] エラー報告 ({model_code} / {target_datetime.strftime("%Y-%m-%d %H:00")})'
  body_lines = [
      'Winds Aloft 予想風アプリにてエラーが発生したため報告します。',
      '',
      f'・報告日時: {reported_at or "未記録"}',
      f'・選択モデル: {model_code}',
      f'・対象日時: {target_datetime.strftime("%Y年%m月%d日 %H:00 JST")}',
      f'・エラー内容: {error_detail or "（画面に表示されたエラー内容をここに記載してください）"}',
  ]
  query = urllib.parse.urlencode(
      {'subject': subject, 'body': '\n'.join(body_lines)},
      quote_via=urllib.parse.quote,
  )
  return f'mailto:{email_to}?{query}'


# --- Streamlit 画面構成 ---
st.set_page_config(page_title='🛫Winds Aloft 予想風作成🛫', layout='wide')

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Meiryo', 'Meiryo UI', 'Hiragino Kaku Gothic ProN', sans-serif !important; }
    div[data-baseweb="select"], div[data-baseweb="input"] { cursor: pointer !important; }
    .mail-report-btn {
        display: inline-block;
        background-color: #1A365D;
        color: #FFFFFF !important;
        text-decoration: none !important;
        padding: 8px 16px;
        border-radius: 6px;
        font-size: 14px;
        font-weight: bold;
        margin-top: 6px;
    }
    .mail-report-btn:hover {
        background-color: #2B6CB0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title('🛫Winds Aloft 予想風 出力🛫')

if 'pdf_bytes' not in st.session_state:
  st.session_state.pdf_bytes = None
if 'pdf_filename' not in st.session_state:
  st.session_state.pdf_filename = ''
if 'info_text' not in st.session_state:
  st.session_state.info_text = ''
if 'current_fig' not in st.session_state:
  st.session_state.current_fig = None
if 'last_error' not in st.session_state:
  st.session_state.last_error = ''
if 'last_error_at' not in st.session_state:
  st.session_state.last_error_at = ''

jst = timezone(timedelta(hours=9))
now_jst = datetime.now(jst)

MODEL_OPTIONS = {
    'ECMWF (欧州中期予報センター)': 'ECMWF',
    '気象庁 JMA (日本)': 'JMA',
    'GFS (アメリカ海洋大気庁)': 'GFS',
    'ICON (ドイツ気象庁)': 'ICON',
}

col1, col2, col3, col4, _ = st.columns([1.6, 1.0, 0.9, 1.2, 1.3])

with col1:
  selected_label = st.selectbox('気象モデル', list(MODEL_OPTIONS.keys()), index=0)
  model_code = MODEL_OPTIONS[selected_label]

with col2:
  selected_date = st.date_input('日付', now_jst.date())

with col3:
  current_hour = now_jst.hour
  all_hours = [(current_hour + i) % 24 for i in range(24)]
  hours_list = [f'{h:02d}:00' for h in all_hours]
  selected_hour_str = st.selectbox('時刻 (JST)', hours_list, index=0)
  selected_hour = int(selected_hour_str.split(':')[0])

with col4:
  st.write(' ')
  st.write(' ')
  if st.session_state.pdf_bytes:
    st.download_button(
        label='📄 PDFをダウンロード',
        data=st.session_state.pdf_bytes,
        file_name=st.session_state.pdf_filename,
        mime='application/pdf',
        type='secondary',
        key='download_top',
    )
  else:
    st.download_button(
        label='📄 PDFをダウンロード',
        data=b'',
        file_name='',
        disabled=True,
        key='download_top_disabled',
    )

target_datetime = datetime.combine(
    selected_date, datetime.min.time()
) + timedelta(hours=selected_hour)

if st.button('データ取得＆予想風を作成', type='primary'):
  st.session_state.last_error = ''
  st.session_state.last_error_at = ''
  loading_container = st.container()

  with loading_container:
    plane_box = st.empty()
    status_text = st.empty()

    # 1. 地図データ準備（0%）
    plane_box.markdown(render_runway_html(0), unsafe_allow_html=True)
    status_text.markdown('**[1/3]** 日本地図データを準備中...')
    geojson_data = get_japan_geojson()
    time.sleep(0.2)

    all_location_data = {}
    total_locs = len(LOCATIONS_CONFIG)
    has_error = False

    # 2. 地点データ取得（滑走アニメーション＆地点名表示）
    for i, loc in enumerate(LOCATIONS_CONFIG, 1):
      pct = int((i / total_locs) * 80)
      plane_box.markdown(render_runway_html(pct), unsafe_allow_html=True)
      status_text.markdown(
          f'**[2/3]** 気象データ（{model_code}）を取得中: **{loc["name"]}**'
      )

      try:
        data_json = fetch_weather_data(loc['lat'], loc['lon'], model_code)
        rows = process_location_data(data_json, target_datetime)
        all_location_data[loc['name']] = rows
      except Exception as e:
        err_msg = f"{loc['name']} のデータ取得に失敗しました。詳細: {e}"
        st.session_state.last_error = err_msg
        st.session_state.last_error_at = datetime.now(jst).strftime(
            '%Y年%m月%d日 %H:%M JST'
        )
        st.error(err_msg)
        has_error = True
        break

      time.sleep(0.18)

    # 3. 図面・PDF生成（テイクオフ準備 90% 〜 離陸 100%）
    if not has_error:
      plane_box.markdown(render_runway_html(90), unsafe_allow_html=True)
      status_text.markdown(
          '**[3/3]** 高度別予想風の表とPDFを出力中...'
      )

      fig = generate_map_figure(
          all_location_data, geojson_data, target_datetime, model_code
      )

      pdf_buffer = io.BytesIO()
      fig.savefig(
          pdf_buffer,
          format='pdf',
          bbox_inches='tight',
          facecolor=fig.get_facecolor(),
      )
      pdf_buffer.seek(0)

      filename = f"WindsAloft_{model_code}_{selected_date.strftime('%Y%m%d')}_{selected_hour:02d}00.pdf"
      executed_at = datetime.now(jst).strftime('%Y年%m月%d日 %H:%M JST')

      st.session_state.pdf_bytes = pdf_buffer.getvalue()
      st.session_state.pdf_filename = filename
      st.session_state.info_text = (
          f'取得日時: <b>{executed_at}</b> ／ 対象日時:'
          f' <b>{selected_date.strftime("%Y年%m月%d日")}'
          f' {selected_hour:02d}:00 JST</b> （モデル: <b>{model_code}</b>）'
      )
      st.session_state.current_fig = fig

      plane_box.markdown(
          render_runway_html(100, is_takeoff=True), unsafe_allow_html=True
      )
      status_text.markdown('✨ **テイクオフ！完成しました。**')
      time.sleep(0.6)

  loading_container.empty()
  if not has_error:
    st.rerun()

# 直近のエラーがある場合の報告ボタン
if st.session_state.last_error:
  mailto_err = build_mailto_link(
      email_to=SUPPORT_EMAIL,
      model_code=model_code,
      target_datetime=target_datetime,
      error_detail=st.session_state.last_error,
      reported_at=st.session_state.last_error_at,
  )
  st.markdown(
      f"""
      <div style="background-color:#FFF5F5; border:1px solid #FEB2B2; padding:12px 16px; border-radius:8px; margin:10px 0;">
          <b>エラーが報告されました</b>（問い合わせ先: <code>{SUPPORT_EMAIL}</code>）<br>
          <a class="mail-report-btn" href="{mailto_err}">✉️ エラーをメールで報告する</a>
      </div>
      """,
      unsafe_allow_html=True,
  )

if st.session_state.pdf_bytes:
  st.markdown(
      f"""
    <div style="
        display: inline-block; background-color: #E6F4EA; color: #137333;
        padding: 8px 16px; border-radius: 8px; font-size: 14px; margin-bottom: 12px; border: 1px solid #CEEAD6;
    ">
        {st.session_state.info_text}
    </div>
    """,
      unsafe_allow_html=True,
  )

  if st.session_state.current_fig:
    st.pyplot(st.session_state.current_fig, clear_figure=True)

# ページ下部の問い合わせ先案内
st.divider()
mailto_general = build_mailto_link(
    email_to=SUPPORT_EMAIL,
    model_code=model_code,
    target_datetime=target_datetime,
    error_detail=st.session_state.last_error,
    reported_at=datetime.now(jst).strftime('%Y年%m月%d日 %H:%M JST'),
)
st.markdown(
    f"""
    <div style="font-size:13px; color:#4A5568;">
        不具合・エラー時の問い合わせ先: <b>{SUPPORT_EMAIL}</b><br>
        <a class="mail-report-btn" href="{mailto_general}">✉️ 問い合わせ・エラー報告メールを作成</a>
    </div>
    """,
    unsafe_allow_html=True,
)
