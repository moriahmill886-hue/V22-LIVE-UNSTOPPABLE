# OMEGA V22 - COMPLETE AND FIXED
import os, json, hashlib, urllib.request, urllib.parse
from datetime import datetime
import numpy as np
import pandas as pd
import pytz
import streamlit as st


st.set_page_config(page_title="OMEGA V22 LIVE", layout="wide", page_icon="🌊")
LAGOS_TZ = pytz.timezone("Africa/Lagos")


MARKETS = {
    "EURUSD": {"td": "EUR/USD", "yf": "EURUSD=X", "friction": 0.06},
    "GBPUSD": {"td": "GBP/USD", "yf": "GBPUSD=X", "friction": 0.07},
    "XAUUSD": {"td": "XAU/USD", "yf": "GC=F", "friction": 0.08},
    "BTCUSD": {"td": "BTC/USD", "yf": "BTC-USD", "friction": 0.12},
    "NAS100": {"td": "NDX", "yf": "^NDX", "friction": 0.08},
}


def get_key(name):
    try:
        v = st.secrets.get(name, "")
    except Exception:
        v = ""
    return str(v or os.getenv(name, "")).strip()


def make_demo(symbol="GBPUSD", n=320, tf="1h"):
    rng = np.random.default_rng(22)
    base = 1.32
    if symbol == "EURUSD":
        base = 1.08
    if symbol == "XAUUSD":
        base = 2650.0
    if symbol == "BTCUSD":
        base = 65000.0
    if symbol == "NAS100":
        base = 21000.0
    freq = "15min"
    if tf == "4h":
        freq = "4h"
    if tf == "1h":
        freq = "1h"
    idx = pd.date_range(end=datetime.now(LAGOS_TZ), periods=n, freq=freq)
    close = base + np.cumsum(rng.normal(0, base * 0.001, n))
    o = np.roll(close, 1)
    o[0] = close[0]
    h = np.maximum(o, close) + base * 0.0004
    l = np.minimum(o, close) - base * 0.0004
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": close}, index=idx)


def sanitize(df):
    try:
        if df is None or df.empty:
            return None
        cols = ["Open", "High", "Low", "Close"]
        out = df[cols].copy()
        for c in cols:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        out = out.replace([np.inf, -np.inf], np.nan).dropna()
        out = out[~out.index.duplicated(keep="last")].sort_index()
        if out.empty:
            return None
        if out.index.tzinfo is None:
            out.index = out.index.tz_localize("UTC").tz_convert(LAGOS_TZ)
        else:
            out.index = out.index.tz_convert(LAGOS_TZ)
        return out.tail(320)
    except Exception:
        return None


def fetch_twelvedata(symbol, tf, api_key):
    if not api_key:
        return None, "NO_KEY"
    spec = MARKETS[symbol]
    interval = "15min"
    if tf == "1h":
        interval = "1h"
    try:
        params = urllib.parse.urlencode({"symbol": spec["td"], "interval": interval, "outputsize": 320, "timezone": "UTC", "apikey": api_key})
        url = "https://api.twelvedata.com/time_series?" + params
        req = urllib.request.Request(url, headers={"User-Agent": "OMEGA-V22"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return None, "TD_TIMEOUT"
    if not isinstance(payload, dict):
        return None, "TD_BAD"
    if payload.get("status") == "error":
        return None, "TD_API"
    values = payload.get("values")
    if not isinstance(values, list) or not values:
        return None, "TD_EMPTY"
    try:
        rows = []
        for v in values:
            rows.append({"Date": pd.to_datetime(v["datetime"], utc=True), "Open": v["open"], "High": v["high"], "Low": v["low"], "Close": v["close"]})
        df = pd.DataFrame(rows).set_index("Date")
        df = sanitize(df)
        if df is None:
            return None, "TD_SCHEMA"
        return df, "LIVE_TWELVEDATA"
    except Exception:
        return None, "TD_PARSE"


def fetch_yahoo(symbol, tf):
    try:
        import yfinance as yf
        spec = MARKETS[symbol]
        period = "14d"
        if tf == "1h":
            period = "180d"
        interval = "15m"
        if tf == "1h":
            interval = "1h"
        raw = yf.download(spec["yf"], period=period, interval=interval, progress=False, auto_adjust=False, threads=False)
        if raw is None or raw.empty:
            return None, "YF_EMPTY"
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = sanitize(raw)
        if df is None:
            return None, "YF_SCHEMA"
        return df, "LIVE_YAHOO"
    except Exception:
        return None, "YF_ERR"


@st.cache_data(ttl=120, show_spinner=False)
def load_v22(symbol, tf, api_key_hash):
    api_key = get_key("TWELVE_DATA_API_KEY")
    df, src = fetch_twelvedata(symbol, tf, api_key)
    if df is not None and len(df) >= 100:
        return df, src, True
    df2, src2 = fetch_yahoo(symbol, tf)
    if df2 is not None and len(df2) >= 100:
        return df2, src2, True
    return make_demo(symbol, 320, tf), "DEMO_FALLBACK", False


def add_ind(df):
    out = df.copy()
    try:
        out["EMA200"] = out["Close"].ewm(span=200, adjust=False).mean()
        out["EMA50"] = out["Close"].ewm(span=50, adjust=False).mean()
        tr = pd.concat([(out["High"]-out["Low"]), (out["High"]-out["Close"].shift()).abs(), (out["Low"]-out["Close"].shift()).abs()], axis=1).max(axis=1)
        out["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
        plus_dm = out["High"].diff().clip(lower=0)
        minus_dm = -out["Low"].diff().clip(upper=0)
        tr_s = tr.rolling(14).mean().replace(0, np.nan)
        plus_di = 100 * (plus_dm.rolling(14).mean() / tr_s)
        minus_di = 100 * (minus_dm.rolling(14).mean() / tr_s)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        out["ADX"] = dx.rolling(14).mean()
    except Exception:
        pass
    return out


def get_regime(df):
    try:
        if df is None or len(df) < 50:
            return "NO_DATA"
        last = df.iloc[-1]
        adx = 0
        if "ADX" in df.columns and pd.notna(last["ADX"]):
            adx = last["ADX"]
        if adx < 20:
            return "CHOP_DO_NOT_TRADE"
        if last["Close"] > last["EMA200"] and last["EMA50"] > last["EMA200"]:
            return "UPTREND"
        if last["Close"] < last["EMA200"] and last["EMA50"] < last["EMA200"]:
            return "DOWNTREND"
        return "RANGE"
    except Exception:
        return "NO_DATA"


def evaluate(df_m15, df_h1, symbol):
    try:
        if df_m15 is None or len(df_m15) < 50:
            return {"signal": "NO_TRADE", "reason": "M15_SHORT", "score": 0}
        df_m = add_ind(df_m15)
        regime_m = get_regime(df_m)
        regime_h1 = "UNKNOWN"
        if df_h1 is not None:
            regime_h1 = get_regime(add_ind(df_h1))
        if regime_m in ("CHOP_DO_NOT_TRADE", "RANGE", "NO_DATA"):
            return {"signal": "NO_TRADE", "reason": "REGIME_" + regime_m, "score": 0}
        up = regime_m == "UPTREND" and regime_h1 in ("UPTREND", "UNKNOWN")
        down = regime_m == "DOWNTREND" and regime_h1 in ("DOWNTREND", "UNKNOWN")
        if not up and not down:
            return {"signal": "NO_TRADE", "reason": "NO_CONFLUENCE", "score": 0}
        last = df_m.iloc[-1]
        atr = float(last["ATR"]) if pd.notna(last["ATR"]) else 0
        adx = float(last["ADX"]) if pd.notna(last["ADX"]) else 0
        if atr <= 0:
            return {"signal": "NO
