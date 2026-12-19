"""
NREL-118 LOAD FORECASTING - ALL ARCHITECTURES

Compares LSTM, GRU, TCN, Transformer and CNN-LSTM on next-hour load forecasting
(5 seeds each, plus seed ensembles), then backtests a recursive 24 h forecast
against a 24 h seasonal-naive baseline.

Key design points
  1. Hydro files are discovered and reported instead of hard-asserting 24.
  2. Scaler is fit only on rows that the training targets/windows actually use.
  3. The calendar features of the TARGET hour are fed to every model (known in advance).
  4. Multiple seeds -> mean +/- std per architecture, plus a seed-ensemble score.
  5. Recursive 24 h forecast does not freeze the exogenous inputs:
       - wind / solar / hydro  -> same hour of the previous day (seasonal naive)
       - companion load series -> follows the model's own prediction
       - calendar              -> true future calendar
  6. The recursive forecast is BACKTESTED on every midnight origin in the test
     period and compared with a 24 h seasonal-naive baseline.
  7. 'best' model can never be Persistence, models are saved per seed.

Usage
  export NREL118_PATH=/path/to/118-Bus      # folder containing Load/ Wind/ Solar/ Hydro/
  python src/nrel118_load_forecasting.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings; warnings.filterwarnings('ignore')

import glob
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# =============================================================================
# CONFIG
# =============================================================================
BASE_PATH = os.environ.get('NREL118_PATH', '/kaggle/input/datasets/mashirafridi/118-bus-data/118-Bus')
N_HOURS = 8784                       # NREL-118: one leap year of hourly data
START_DATE = '2024-01-01 00:00'      # VERIFY against the dataset documentation
TARGET = 'load_DA_total'             # day-ahead load is itself a forecast; use
COMPANION = 'load_RT_total'          # 'load_RT_total' / 'load_DA_total' to target actual-like load
WINDOW_SIZE = 24
SEEDS = [42, 7, 123, 2024, 99]
UNITS, DROP = 64, 0.2
ARCHS = ['LSTM', 'GRU', 'TCN', 'Transformer', 'CNN-LSTM']

print("=" * 70)
print("NREL-118 LOAD FORECASTING - ALL ARCHITECTURES")
print("=" * 70)
print("GPU:", tf.test.gpu_device_name() or "CPU")

# =============================================================================
# 1. LOAD TIME-SERIES FILES
# =============================================================================
def read_series(path):
    d = pd.read_csv(path)
    v = pd.to_numeric(d.iloc[:, 1], errors='coerce').to_numpy('float64')
    if len(v) < N_HOURS:
        raise ValueError(f"{path}: only {len(v)} rows")
    v = v[:N_HOURS]
    if np.isnan(v).any():
        raise ValueError(f"{path}: NaN")
    return v

def read_group(pattern, expected=None):
    files = sorted(glob.glob(os.path.join(BASE_PATH, pattern)))
    if expected is not None:
        assert len(files) == expected, f"{pattern}: {len(files)} != {expected}"
    assert len(files) > 0, f"{pattern}: no files found"
    return files, np.stack([read_series(f) for f in files], axis=1)

load_da = [read_series(f'{BASE_PATH}/Load/DA/LoadR{r}DA.csv') for r in (1, 2, 3)]
load_rt = [read_series(f'{BASE_PATH}/Load/RT/LoadR{r}RT.csv') for r in (1, 2, 3)]
wind_da_files, wind_da = read_group('Wind/DA/Wind*DA.csv', 17)
wind_rt_files, wind_rt = read_group('Wind/RT/Wind*RT.csv', 17)
solar_da_files, solar_da = read_group('Solar/DA/Solar*DA.csv', 75)
solar_rt_files, solar_rt = read_group('Solar/RT/Solar*RT.csv', 75)

# Hydro: do not hard-assert; show what was matched and what was not.
hydro_files, hydro = read_group('Hydro/Hydro [0-9]*.csv')
all_hydro = sorted(glob.glob(os.path.join(BASE_PATH, 'Hydro', '*.csv')))
unmatched = [os.path.basename(f) for f in all_hydro if f not in hydro_files]
print(f"Hydro files matched: {len(hydro_files)} | other CSVs in Hydro/: {len(unmatched)}")
if unmatched:
    print("  NOT matched by the pattern (check they are not hourly series):", unmatched[:10])

files_used = {'load': 6,
              'wind': len(wind_da_files) + len(wind_rt_files),
              'solar': len(solar_da_files) + len(solar_rt_files),
              'hydro': len(hydro_files)}
files_used['total_time_series_files'] = sum(files_used.values())
print("Time-series files read:", files_used)

total_load_da = sum(load_da)
total_load_rt = sum(load_rt)
print(f"Load DA range: {total_load_da.min():.2f} - {total_load_da.max():.2f} MW "
      f"(mean {total_load_da.mean():.2f}, std {total_load_da.std():.2f})")

# Calendar features (known in advance, also for future hours)
timestamps = pd.date_range(START_DATE, periods=N_HOURS, freq='h')
future_timestamps = pd.date_range(timestamps[-1] + pd.Timedelta(hours=1), periods=24, freq='h')

def calendar_features(ix):
    f = {'hour_sin': np.sin(2 * np.pi * ix.hour / 24), 'hour_cos': np.cos(2 * np.pi * ix.hour / 24),
         'doy_sin': np.sin(2 * np.pi * ix.dayofyear / 366), 'doy_cos': np.cos(2 * np.pi * ix.dayofyear / 366)}
    for k in range(7):
        f[f'dow_{k}'] = (ix.dayofweek == k).astype('float64')
    return f

cal_hist, cal_future = calendar_features(timestamps), calendar_features(future_timestamps)
CAL_COLS = list(cal_hist)

feature_dict = {
    'load_DA_total': total_load_da, 'load_RT_total': total_load_rt,
    'wind_DA_total': wind_da.sum(1), 'wind_RT_total': wind_rt.sum(1),
    'solar_DA_total': solar_da.sum(1), 'solar_RT_total': solar_rt.sum(1),
    'hydro_total': hydro.sum(1), **cal_hist}
FEATURES = list(feature_dict)
feature_matrix = np.stack([feature_dict[c] for c in FEATURES], axis=1)
N_FEAT = len(FEATURES)
TARGET_IDX = FEATURES.index(TARGET)
COMP_IDX = FEATURES.index(COMPANION)
CAL_IDX = [FEATURES.index(c) for c in CAL_COLS]
N_CAL = len(CAL_IDX)

# =============================================================================
# 2. SPLITS, SCALING, SEQUENCES
# =============================================================================
n_seq = N_HOURS - WINDOW_SIZE                    # one target per hour after the first window
train_split = int(0.70 * n_seq)
val_split = int(0.85 * n_seq)

# Scaler sees only rows used by training windows/targets (positions < train_split + WINDOW_SIZE)
scaler = MinMaxScaler((0, 1)).fit(feature_matrix[:train_split + WINDOW_SIZE])
scaled_data = scaler.transform(feature_matrix).astype('float32')
T_MIN, T_RANGE = scaler.data_min_[TARGET_IDX], scaler.data_range_[TARGET_IDX]
to_mw = lambda a: np.asarray(a) * T_RANGE + T_MIN
scaled_comp = lambda mw: (mw - scaler.data_min_[COMP_IDX]) / scaler.data_range_[COMP_IDX]

def create_sequences(data):
    X = np.stack([data[i - WINDOW_SIZE:i] for i in range(WINDOW_SIZE, len(data))]).astype('float32')
    C = data[WINDOW_SIZE:, CAL_IDX].astype('float32')            # calendar of the TARGET hour
    y = data[WINDOW_SIZE:, TARGET_IDX:TARGET_IDX + 1].astype('float32')
    return X, C, y

X, C, y = create_sequences(scaled_data)
sl_tr, sl_va, sl_te = slice(0, train_split), slice(train_split, val_split), slice(val_split, None)
X_train, C_train, y_train = X[sl_tr], C[sl_tr], y[sl_tr]
X_val, C_val, y_val = X[sl_va], C[sl_va], y[sl_va]
X_test, C_test, y_test = X[sl_te], C[sl_te], y[sl_te]
y_true = to_mw(y_test).flatten()
print(f"Target: {TARGET} | features: {N_FEAT} | train {len(X_train)} val {len(X_val)} test {len(X_test)}")

# =============================================================================
# 3. MODELS (same inputs, same head; only the encoder differs)
# =============================================================================
@tf.keras.utils.register_keras_serializable(package='nrel')
class PosEmb(layers.Layer):
    def build(self, s):
        self.pe = self.add_weight(name='pe', shape=(s[1], s[2]), initializer='random_normal')
    def call(self, x):
        return x + self.pe

def encoder(kind, x, L=WINDOW_SIZE):
    if kind == 'LSTM':
        h = layers.LSTM(UNITS, return_sequences=True)(x); h = layers.Dropout(DROP)(h)
        return layers.LSTM(UNITS)(h)
    if kind == 'GRU':
        h = layers.GRU(UNITS, return_sequences=True)(x); h = layers.Dropout(DROP)(h)
        return layers.GRU(UNITS)(h)
    if kind == 'TCN':
        h = layers.Conv1D(UNITS, 1)(x)
        for d in (1, 2, 4, 8):
            c = layers.Conv1D(UNITS, 3, padding='causal', dilation_rate=d, activation='relu')(h)
            c = layers.Dropout(DROP)(c)
            c = layers.Conv1D(UNITS, 3, padding='causal', dilation_rate=d, activation='relu')(c)
            h = layers.LayerNormalization()(layers.Add()([h, c]))
        return layers.Concatenate()([layers.Flatten()(layers.Cropping1D((L - 1, 0))(h)),
                                     layers.GlobalAveragePooling1D()(h)])
    if kind == 'Transformer':
        h = PosEmb()(layers.Dense(UNITS)(x))
        for _ in range(2):
            att = layers.MultiHeadAttention(num_heads=4, key_dim=UNITS // 4)(h, h)
            h = layers.LayerNormalization()(layers.Add()([h, layers.Dropout(DROP)(att)]))
            ff = layers.Dense(UNITS)(layers.Dense(2 * UNITS, activation='relu')(h))
            h = layers.LayerNormalization()(layers.Add()([h, layers.Dropout(DROP)(ff)]))
        return layers.Concatenate()([layers.Flatten()(layers.Cropping1D((L - 1, 0))(h)),
                                     layers.GlobalAveragePooling1D()(h)])
    if kind == 'CNN-LSTM':
        h = layers.Conv1D(UNITS, 3, padding='same', activation='relu')(x)
        h = layers.MaxPooling1D(2)(h)
        h = layers.LSTM(UNITS, return_sequences=True)(h); h = layers.Dropout(DROP)(h)
        return layers.LSTM(UNITS)(h)
    raise ValueError(kind)

def build_model(kind):
    x = layers.Input((WINDOW_SIZE, N_FEAT), name='window')
    c = layers.Input((N_CAL,), name='target_hour_calendar')
    z = layers.Concatenate()([encoder(kind, x), c])
    z = layers.Dense(32, activation='relu')(z)
    return models.Model([x, c], layers.Dense(1)(z), name=f"{kind.lower().replace('-', '_')}_next_hour")

# =============================================================================
# 4. TRAIN: ARCHITECTURES x SEEDS
# =============================================================================
def metrics(yt, p):
    return dict(MAPE=mean_absolute_percentage_error(yt, p) * 100,
                RMSE_MW=float(np.sqrt(mean_squared_error(yt, p))),
                MAE_MW=float(np.mean(np.abs(yt - p))),
                R2=r2_score(yt, p))

models_trained = {k: [] for k in ARCHS}
per_seed, test_preds, epochs_log = {k: [] for k in ARCHS}, {k: [] for k in ARCHS}, {k: [] for k in ARCHS}

for kind in ARCHS:
    for s in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(s)
        m = build_model(kind)
        m.compile(optimizer='adam', loss='mse', metrics=['mae'])
        es = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        h = m.fit([X_train, C_train], y_train, epochs=100, batch_size=64,
                  validation_data=([X_val, C_val], y_val), callbacks=[es], verbose=0)
        p = to_mw(m.predict([X_test, C_test], verbose=0)).flatten()
        models_trained[kind].append(m)
        test_preds[kind].append(p)
        per_seed[kind].append(metrics(y_true, p))
        epochs_log[kind].append(len(h.history['loss']))
    mm = pd.DataFrame(per_seed[kind])
    print(f"{kind:12s} MAPE {mm.MAPE.mean():.2f}+/-{mm.MAPE.std():.2f}%  "
          f"R2 {mm.R2.mean():.4f}  RMSE {mm.RMSE_MW.mean():.0f} MW  epochs {np.mean(epochs_log[kind]):.0f}")

rows = {}
for kind in ARCHS:
    mm = pd.DataFrame(per_seed[kind])
    ens = metrics(y_true, np.mean(test_preds[kind], 0))
    rows[kind] = dict(MAPE=mm.MAPE.mean(), MAPE_std=mm.MAPE.std(), RMSE_MW=mm.RMSE_MW.mean(),
                      MAE_MW=mm.MAE_MW.mean(), R2=mm.R2.mean(),
                      ENS_MAPE=ens['MAPE'], ENS_RMSE_MW=ens['RMSE_MW'], ENS_R2=ens['R2'])

# Persistence baseline (last observed hour)
persist = to_mw(X_test[:, -1, TARGET_IDX])
rows['Persistence'] = {**metrics(y_true, persist), 'MAPE_std': 0.0,
                       'ENS_MAPE': np.nan, 'ENS_RMSE_MW': np.nan, 'ENS_R2': np.nan}
rows['Persistence'] = {k: rows['Persistence'][k] for k in
                       ['MAPE', 'MAPE_std', 'RMSE_MW', 'MAE_MW', 'R2', 'ENS_MAPE', 'ENS_RMSE_MW', 'ENS_R2']}

tab = pd.DataFrame(rows).T.sort_values('MAPE').round(4)
print(f"\n=== Next-hour test results (mean over {len(SEEDS)} seeds; ENS_* = seed ensemble) ===")
print(tab.to_string())
os.makedirs('./results', exist_ok=True)
tab.to_csv('./results/next_hour_all_archs.csv')

# =============================================================================
# 5. FIGURES
# =============================================================================
fig_dir = './figures'; os.makedirs(fig_dir, exist_ok=True)
order = list(tab.index)
plt.figure(figsize=(10, 4))
plt.bar(order, tab['MAPE'], yerr=tab['MAPE_std'], capsize=4, color='steelblue')
for i, k in enumerate(order):
    plt.text(i, tab.loc[k, 'MAPE'] + tab.loc[k, 'MAPE_std'], f"{tab.loc[k, 'MAPE']:.2f}", ha='center', va='bottom')
plt.ylabel('MAPE (%)'); plt.title(f'Next-hour MAPE, mean +/- std over {len(SEEDS)} seeds')
plt.xticks(rotation=20); plt.tight_layout()
plt.savefig(f'{fig_dir}/next_hour_archs_mape.png', dpi=200); plt.show()

best = next(k for k in order if k in ARCHS)        # best NEURAL model (never 'Persistence')
pred_best = np.mean(test_preds[best], 0)
plt.figure(figsize=(15, 5))
plt.plot(y_true[-300:], 'k', lw=1.5, label='Actual')
plt.plot(pred_best[-300:], '--', color='cyan', lw=1.5, label=f'{best} (seed ensemble)')
plt.title(f'Last 300 test hours - {best}'); plt.ylabel('MW')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(f'{fig_dir}/next_hour_best_300h.png', dpi=200); plt.show()

# =============================================================================
# 6. RECURSIVE 24 h FORECAST (batched) + BACKTEST
# =============================================================================
def recursive_forecast(model_list, windows, fut_cal):
    """
    windows : (n, 24, N_FEAT) scaled history before each origin
    fut_cal : (n, 24, N_CAL)  scaled true calendar of the 24 future hours
    Exogenous series (wind/solar/hydro) use the same hour of the previous day.
    The companion load follows the model's own prediction (assumes DA ~ RT in MW).
    """
    win = windows.copy()
    base = windows.copy()                          # untouched copy: row h == same hour, 24 h earlier
    out = np.zeros((len(win), 24), dtype='float64')
    for h in range(24):
        preds = np.mean([m.predict([win, fut_cal[:, h, :]], verbose=0, batch_size=512)[:, 0]
                         for m in model_list], axis=0)
        out[:, h] = preds
        row = base[:, h, :].copy()
        row[:, CAL_IDX] = fut_cal[:, h, :]
        row[:, TARGET_IDX] = preds
        row[:, COMP_IDX] = scaled_comp(to_mw(preds))
        win = np.concatenate([win[:, 1:], row[:, None, :]], axis=1)
    return to_mw(out)

# ---- Backtest on every midnight origin inside the test period ----------------
test_start_pos = val_split + WINDOW_SIZE           # first test target position in the hourly series
origins = [t for t in range(test_start_pos, N_HOURS - 24 + 1) if timestamps[t].hour == 0]
bt_win = np.stack([scaled_data[t - WINDOW_SIZE:t] for t in origins])
bt_cal = np.stack([scaled_data[t:t + 24][:, CAL_IDX] for t in origins])
bt_true = np.stack([to_mw(scaled_data[t:t + 24, TARGET_IDX]) for t in origins])
print(f"\n[6] Backtesting recursive 24 h forecast on {len(origins)} test-period days ...")

bt_pred = {k: recursive_forecast(models_trained[k], bt_win, bt_cal) for k in ARCHS}
bt_pred['Average'] = np.mean([bt_pred[k] for k in ARCHS], 0)
bt_pred['SeasonalNaive-24h'] = to_mw(bt_win[:, :, TARGET_IDX])   # load at same hour yesterday

bt_rows = {}
for k, P in bt_pred.items():
    mape_h = np.mean(np.abs(bt_true - P) / bt_true, axis=0) * 100
    bt_rows[k] = dict(MAPE=np.mean(np.abs(bt_true - P) / bt_true) * 100,
                      RMSE_MW=float(np.sqrt(np.mean((bt_true - P) ** 2))),
                      MAE_MW=float(np.mean(np.abs(bt_true - P))),
                      MAPE_h1=mape_h[0], MAPE_h12=mape_h[11], MAPE_h24=mape_h[23])
bt_tab = pd.DataFrame(bt_rows).T.sort_values('MAPE').round(3)
print(bt_tab.to_string())
bt_tab.to_csv('./results/recursive_24h_backtest.csv')

plt.figure(figsize=(11, 5))
for k, P in bt_pred.items():
    plt.plot(range(1, 25), np.mean(np.abs(bt_true - P) / bt_true, axis=0) * 100,
             lw=2.5 if k in ('Average', 'SeasonalNaive-24h') else 1.2,
             ls='--' if k in ('Average', 'SeasonalNaive-24h') else '-', label=k)
plt.xlabel('Hours ahead'); plt.ylabel('MAPE (%)'); plt.title('Recursive 24 h backtest - error vs. horizon')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(f'{fig_dir}/recursive_backtest_mape_by_horizon.png', dpi=200); plt.show()

# ---- Real forecast for the 24 h after the last observation -------------------
cal_future_raw = np.stack([cal_future[c] for c in CAL_COLS], axis=1)
cal_future_scaled = ((cal_future_raw - scaler.data_min_[CAL_IDX]) / scaler.data_range_[CAL_IDX]).astype('float32')
last_win = scaled_data[-WINDOW_SIZE:][None]
fut_cal = cal_future_scaled[None]

forecasts = {k: recursive_forecast(models_trained[k], last_win, fut_cal)[0] for k in ARCHS}
for k in ARCHS:
    print(f"   {k:12s} peak {forecasts[k].max():.0f} MW  min {forecasts[k].min():.0f} MW  mean {forecasts[k].mean():.0f} MW")
forecasts['Average'] = np.mean([forecasts[k] for k in ARCHS], 0)
spread = np.ptp([forecasts[k].mean() for k in ARCHS])
print(f"   spread of architecture means: {spread:.0f} MW (compare with one-step RMSE above)")

fc_df = pd.DataFrame({'Hour': range(1, 25), 'Timestamp': future_timestamps,
                      **{f'{k}_MW': forecasts[k] for k in forecasts}})
fc_df.to_csv(f'{fig_dir}/next24h_forecast_all_archs.csv', index=False)

plt.figure(figsize=(12, 5))
for k in ARCHS:
    plt.plot(range(1, 25), forecasts[k], label=k)
plt.plot(range(1, 25), forecasts['Average'], 'k--', lw=2, label='Average')
plt.xlabel('Hour ahead'); plt.ylabel('Load (MW)')
plt.title('Recursive 24-hour load forecast - all architectures (seed ensembles)')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(f'{fig_dir}/next24h_forecast_all_archs.png', dpi=200); plt.show()

# =============================================================================
# 7. SAVE MODELS + CONFIG
# =============================================================================
os.makedirs('./models', exist_ok=True)
for kind, ml in models_trained.items():
    for s, m in zip(SEEDS, ml):
        m.save(f"./models/{kind.lower()}_seed{s}_next_hour.keras")
with open('./models/scaler_nrel118.pkl', 'wb') as f:
    pickle.dump(scaler, f)

config = {
    'dataset': 'NREL-118 (all matched time-series files)',
    'files_used': files_used,
    'target': TARGET, 'companion': COMPANION,
    'features': FEATURES, 'window_size': WINDOW_SIZE,
    'seeds': SEEDS, 'architectures': ARCHS,
    'next_hour_metrics': tab.to_dict(orient='index'),
    'recursive_backtest': bt_tab.to_dict(orient='index'),
    'forecast_24h': {k: np.asarray(v).tolist() for k, v in forecasts.items()},
}
with open('./models/model_config_all_archs.json', 'w') as f:
    json.dump(config, f, indent=4, default=float)

print("\nSaved: ./results, ./figures, ./models")
print("=" * 70)
