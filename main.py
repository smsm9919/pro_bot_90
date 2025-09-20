
import time
import requests
import hmac
import hashlib
import json
import os
import pandas as pd
import numpy as np
from flask import Flask, render_template_string
from threading import Thread
from collections import deque
from urllib.parse import urlencode
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
import traceback

try:
    from termcolor import colored
except:
    os.system("pip install termcolor")
    from termcolor import colored

app = Flask(__name__)

total_trades = 0
successful_trades = 0
failed_trades = 0
trade_log = deque(maxlen=20)
compound_profit = 0.0
last_direction = None

COOLDOWN_PERIOD = 600
last_trade_time = 0

def log_status(title, value, color="white"):
    print(colored(f"{title:<25}: {value}", color))

@app.route('/')
def dashboard():
    global current_price, ema_200_value, rsi_value, adx_value, update_time
    return render_template_string('''
    <!DOCTYPE html>
    <html><body>OK</body></html>
    ''', 
    symbol=SYMBOL.replace('-', '/'),
    total_trades=total_trades,
    successful_trades=successful_trades,
    failed_trades=failed_trades,
    compound_profit=compound_profit,
    leverage=LEVERAGE,
    risk_per_trade=TRADE_PORTION*100,
    trade_log=trade_log,
    position_open=position_open,
    position_side=position_side,
    position_entry=entry_price,
    position_tp=tp_price,
    position_sl=sl_price,
    position_pnl=current_pnl,
    current_price=current_price,
    ema_200=ema_200_value,
    rsi=rsi_value,
    adx=adx_value,
    update_time=update_time)

def run_flask_app():
    port = int(os.getenv("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)

def start_dashboard():
    Thread(target=run_flask_app, daemon=True).start()

API_KEY = os.getenv("BINGX_API_KEY","test")
API_SECRET = os.getenv("BINGX_API_SECRET","secret")
BASE_URL = "https://open-api.bingx.com"

SYMBOL = "DOGE-USDT"
INTERVAL = "15m"
LEVERAGE = 10
TRADE_PORTION = 0.60
ATR_PERIOD = 14
TOLERANCE = 0.0005

MIN_ATR = 0.001
MIN_TP_PERCENT = 0.45

position_open = False
position_side = None
entry_price = 0.0
tp_price = 0.0
sl_price = 0.0
current_quantity = 0.0
current_atr = 0.0
current_pnl = 0.0
current_price = 0.0
ema_200_value = 0.0
rsi_value = 0.0
adx_value = 0.0
update_time = ""

initial_balance = 0.0

def safe_dataframe_from(data, columns):
    try:
        if not data or len(data) == 0:
            return pd.DataFrame(columns=columns)
        cleaned_data = []
        for row in data:
            if len(row) >= len(columns):
                cleaned_data.append(row[:len(columns)])
            else:
                padded_row = row + [None] * (len(columns) - len(row))
                cleaned_data.append(padded_row)
        df = pd.DataFrame(cleaned_data, columns=columns)
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
            df = df.dropna(subset=["timestamp"])
            if not df.empty:
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                df = df.set_index("timestamp").sort_index()
        return df
    except Exception as e:
        print(f"❌ Error creating DataFrame: {e}")
        return pd.DataFrame(columns=columns)

def get_signature(params):
    query_string = "&".join([f"{key}={value}" for key, value in params.items()])
    return hmac.new(API_SECRET.encode(), query_string.encode(), hashlib.sha256).hexdigest()

def safe_api_request(method, endpoint, params=None, data=None):
    try:
        url = f"{BASE_URL}{endpoint}"
        headers = {"X-BX-APIKEY": API_KEY}
        timestamp = str(int(time.time() * 1000))
        if params is None: params = {}
        params["timestamp"] = timestamp
        params["signature"] = get_signature(params)
        if method == "GET":
            response = requests.get(url, headers=headers, params=params, timeout=10)
        elif method == "POST":
            response = requests.post(url, headers=headers, params=params, json=data, timeout=10)
        else:
            return None
        if response.status_code != 200:
            return None
        try:
            return response.json()
        except json.JSONDecodeError:
            return None
    except Exception as e:
        return None

def get_open_position():
    return None

def get_klines():
    try:
        response = requests.get(
            f"{BASE_URL}/openApi/swap/v2/quote/klines",
            params={"symbol": SYMBOL, "interval": INTERVAL, "limit": 200},
            timeout=10
        )
        if response.status_code == 200:
            data = response.json().get("data", [])
            if data:
                return safe_dataframe_from(data, ["timestamp", "open", "high", "low", "close", "volume"])
        return pd.DataFrame()
    except Exception as e:
        return pd.DataFrame()

def calculate_adx(df, period=14):
    try:
        if len(df) < period * 2: return pd.Series()
        high = df["high"]; low = df["low"]; close = df["close"]
        plus_dm = high.diff(); minus_dm = -low.diff()
        plus_dm[plus_dm < 0] = 0; minus_dm[minus_dm < 0] = 0
        tr1 = pd.DataFrame(high - low)
        tr2 = pd.DataFrame(abs(high - close.shift(1)))
        tr3 = pd.DataFrame(abs(low - close.shift(1)))
        tr = pd.concat([tr1,tr2,tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.ewm(alpha=1/period).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(alpha=1/period).mean() / atr)
        dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
        adx = dx.ewm(alpha=1/period).mean()
        return adx
    except Exception as e:
        return pd.Series()

def calculate_sma(series, period):
    if len(series) < period: return pd.Series()
    return series.rolling(period).mean()

def calculate_ema(series, period):
    if len(series) < period: return pd.Series()
    return series.ewm(span=period, adjust=False).mean()

def price_range_percent(df, lookback=20):
    if len(df) < lookback: return 0.0
    recent = df["close"].iloc[-lookback:]
    highest = recent.max(); lowest = recent.min()
    return ((highest - lowest) / lowest) * 100

def calculate_supertrend(df, period=10, multiplier=3):
    try:
        if len(df) < period * 2: return pd.Series(), pd.Series()
        high=df["high"]; low=df["low"]; close=df["close"]
        hl2=(high+low)/2
        atr_indicator = AverageTrueRange(high=high, low=low, close=close, window=period)
        atr = atr_indicator.average_true_range()
        if atr.empty: return pd.Series(), pd.Series()
        upper_band = hl2 + (multiplier * atr); lower_band = hl2 - (multiplier * atr)
        supertrend = pd.Series(np.zeros(len(close)), index=close.index)
        direction = pd.Series(np.ones(len(close)), index=close.index)
        for i in range(1, len(close)):
            if close.iloc[i] > upper_band.iloc[i-1]: direction.iloc[i] = 1
            elif close.iloc[i] < lower_band.iloc[i-1]: direction.iloc[i] = -1
            else:
                direction.iloc[i] = direction.iloc[i-1]
                if direction.iloc[i] == 1 and lower_band.iloc[i] < lower_band.iloc[i-1]:
                    lower_band.iloc[i] = lower_band.iloc[i-1]
                if direction.iloc[i] == -1 and upper_band.iloc[i] > upper_band.iloc[i-1]:
                    upper_band.iloc[i] = upper_band.iloc[i-1]
        supertrend = np.where(direction == 1, lower_band, upper_band)
        return pd.Series(supertrend, index=df.index), pd.Series(direction, index=df.index)
    except Exception as e:
        return pd.Series(), pd.Series()

def balanced_risk(entry_price, atr_value, direction):
    if direction == "BUY":
        tp = entry_price + atr_value * 1.6; sl = entry_price - atr_value * 1.2
    else:
        tp = entry_price - atr_value * 1.6; sl = entry_price + atr_value * 1.2
    return round(tp, 5), round(sl, 5)

def keep_alive():
    def ping():
        while True:
            try:
                port = int(os.getenv("PORT", 8080))
                requests.get(f"http://0.0.0.0:{port}", timeout=5)
            except: pass
            time.sleep(60)
    Thread(target=ping, daemon=True).start()

if __name__ == '__main__':
    keep_alive()
    start_dashboard()
