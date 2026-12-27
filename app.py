# OMEGA V22 - LIVE & UNSTOPPABLE - TWELVEDATA FIRST
# Single file | Loads in <60s on Streamlit Cloud | Python 3.11 compatible
import os, time, json, hashlib, csv, urllib.request, urllib.parse, sqlite3, threading
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytz
import streamlit as st


st.set_page_config(page_title="OMEGA V22 LIVE", layout="wide", page_icon="🌊")
LAGOS_TZ = pytz.timezone("Africa/Lagos")


MARKETS = {
    "EURUSD": {"td": "EUR/USD", "yf": "EURUSD=X", "dec": 5, "min_stop": 0.0008, "friction": 0.06},
    "GBPUSD": {"td": "GBP/USD", "yf": "GBPUSD=X", "dec": 5, "min_stop": 0.0010, "friction": 0.07},
    "XAUUSD": {"td": "XAU/USD", "yf": "GC=F", "dec": 2, "min_stop": 2.50, "friction": 0.08},
    "BTCUSD": {"td": "BTC/USD", "yf": "BTC-USD", "dec": 2, "min_stop": 250.0, "friction": 0.12},
    "NAS100": {"td": "NDX", "yf": "^NDX", "dec": 2, "min_stop": 25.0, "friction": 0.08},
}


def get_key(name):
    try:
        v = st.secrets.get(name, "")
    except Exception:
        v = ""
    return str(v or os.getenv(name, "")).strip()


def make_demo(symbol="GBPUSD", n=320, tf="1h"):
    rng = np.random.default_rng(22)
    base = 1.32 if symbol == "GBPUSD" else 1.08 if symbol == "EURUSD" else 2650.0 if symbol == "XAUUSD" else 65000.0 if symbol == "BTCUSD" else 21000.0
    freq = "15min" if tf == "15m" else "4h" if tf == "4h" else "1h"
    vol = 0.0004 if tf == "15m" else 0.002 if tf == "4h" else 0.001
    idx = pd.date_range(end=datetime.now(LAGOS_TZ), periods=n, freq=freq)
    trend = np.linspace(0, base * 0.02, n)
    close = base + trend + np.cumsum(rng.normal(0, base * vol * 0.3, n))
    o = np.roll(close, 1); o[0] = close[0]
    h = np.maximum(o, close) + base * vol * 0.4
    l = np.minimum(o, close) - base * vol * 0.4
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": close}, index=idx)


def sanitize(df, tf):
    try:
        if df is None or df.empty: return None
        cols = ["Open", "High", "Low", "Close"]
        if not all(c in df.columns for c in cols): return None
        out = df[cols].copy()
        for c in cols: out[c] = pd.to_numeric(out[c], errors="coerce")
        out = out.replace([np.inf, -np.inf], np.nan).dropna()
        out = out[~out.index.duplicated(keep="last")].sort_index()
        if out.empty or (out[cols] <= 0).any().any(): return None
        if out.index.tzinfo is None:
            out.index = out.index.tz_localize("UTC").tz_convert(LAGOS_TZ)
        else:
            out.index = out.index.tz_convert(LAGOS_TZ)
        return out.tail(320)
    except Exception:
        return None


def fetch_twelvedata(symbol, tf, api_key):
    if not api_key: return None, "NO_KEY"
    spec = MARKETS[symbol]
    interval = "15min" if tf == "15m" else "1h"
    try:
        params = urllib.parse.urlencode({"symbol": spec["td"], "interval": interval, "outputsize": 320, "timezone": "UTC", "apikey": api_key})
        url = f"https://api.twelvedata.com/time_series?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "OMEGA-V22"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return None, f"TD_TIMEOUT:{type(e).__name__}"
    if not isinstance(payload, dict) or payload.get("status") == "error":
        return None, f"TD_API:{payload.get('code','ERR') if isinstance(payload, dict) else 'BAD'}"
    values = payload.get("values")
    if not isinstance(values, list) or not values: return None, "TD_EMPTY"
    try:
        rows = [{"Date": pd.to_datetime(v["datetime"], utc=True), "Open": v["open"], "High": v["high"], "Low": v["low"], "Close": v["close"]} for v in values]
        df = pd.DataFrame(rows).set_index("Date")
        df = sanitize(df, tf)
        if df is None: return None, "TD_SCHEMA"
        if tf == "4h":
            df = df.resample("4h", label="left", closed="left").agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
        return df, "LIVE_TWELVEDATA"
    except Exception:
        return None, "TD_PARSE"


def fetch_yahoo(symbol, tf):
    try:
        import yfinance as yf
        spec = MARKETS[symbol]
        period = "14d" if tf == "15m" else "180d"
        interval = "15m" if tf == "15m" else "1h"
        raw = yf.download(spec["yf"], period=period, interval=interval, progress=False, auto_adjust=False, threads=False)
        if raw is None or raw.empty: return None, "YF_EMPTY"
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = sanitize(raw, tf)
        if df is None: return None, "YF_SCHEMA"
        if tf == "4h":
            df = df.resample("4h", label="left", closed="left").agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
        return df, "LIVE_YAHOO"
    except Exception as e:
        return None, f"YF_ERR:{type(e).__name__}"


@st.cache_data(ttl=120, show_spinner=False)
def load_v22(symbol, tf, api_key_hash):
    api_key = get_key("TWELVE_DATA_API_KEY")
    df, src = fetch_twelvedata(symbol, tf, api_key)
    if df is not None and len(df) >= 100:
        return df, src, True
    df2, src2 = fetch_yahoo(symbol, tf)
    if df2 is not None and len(df2) >= 100:
        return df2, src2, True
    return make_demo(symbol, 320, tf), f"DEMO_FALLBACK ({src}|{src2})", False


def add_ind(df):
    out = df.copy()
    try:
        out["EMA200"] = out["Close"].ewm(span=200, adjust=False).mean()
        out["EMA50"] = out["Close"].ewm(span=50, adjust=False).mean()
        tr = pd.concat([(out["High"]-out["Low"]), (out["High"]-out["Close"].shift()).abs(), (out["Low"]-out["Close"].shift()).abs()], axis=1).max(axis=1)
        out["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
        plus_dm = out["High"].diff().clip(lower=0); minus_dm = -out["Low"].diff().clip(upper=0)
        tr_s = tr.rolling(14).mean().replace(0, np.nan)
        plus_di = 100 * (plus_dm.rolling(14).mean() / tr_s); minus_di = 100 * (minus_dm.rolling(14).mean() / tr_s)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        out["ADX"] = dx.rolling(14).mean()
    except Exception: pass
    return out


def get_regime(df):
    try:
        if df is None or len(df) < 50: return "NO_DATA"
        last = df.iloc[-1]
        adx = last["ADX"] if "ADX" in df.columns and pd.notna(last["ADX"]) else 0
        if adx < 20: return "CHOP_DO_NOT_TRADE"
        if last["Close"] > last["EMA200"] and last["EMA50"] > last["EMA200"]: return "UPTREND"
        if last["Close"] < last["EMA200"] and last["EMA50"] < last["EMA200"]: return "DOWNTREND"
        return "RANGE"
    except Exception: return "NO_DATA"


def evaluate(df_m15, df_h1, symbol):
    try:
        if df_m15 is None or len(df_m15) < 50: return {"signal":"NO_TRADE","reason":"M15_SHORT","score":0}
        df_m = add_ind(df_m15); regime_m = get_regime(df_m)
        regime_h1 = get_regime(add_ind(df_h1)) if df_h1 is not None else "UNKNOWN"
        if regime_m in ("CHOP_DO_NOT_TRADE","RANGE","NO_DATA"): return {"signal":"NO_TRADE","reason":f"REGIME:{regime_m}","score":0,"regime":regime_m}
        up = regime_m=="UPTREND" and regime_h1 in ("UPTREND","UNKNOWN"); down = regime_m=="DOWNTREND" and regime_h1 in ("DOWNTREND","UNKNOWN")
        if not (up or down): return {"signal":"NO_TRADE","reason":f"NO_CONFLUENCE_M15:{regime_m}_H1:{regime_h1}","score":0}
        last = df_m.iloc[-1]; atr = float(last["ATR"]) if pd.notna(last["ATR"]) else 0; adx = float(last["ADX"]) if pd.notna(last["ADX"]) else 0
        if atr <= 0: return {"signal":"NO_TRADE","reason":"ATR_ZERO","score":0}
        spec = MARKETS[symbol]; rh = df_m["High"].iloc[-20:-1].max(); rl = df_m["Low"].iloc[-20:-1].min()
        sig = "NO_TRADE"
        if up and last["Close"] > rh: sig="BUY"
        elif down and last["Close"] < rl: sig="SELL"
        else: return {"signal":"NO_TRADE","reason":"NO_RETEST","score":0,"regime":regime_m}
        sl_m = 1.0 if adx < 30 else 1.4; tp_m = 2.2 if adx < 30 else 2.8
        if sig=="BUY": sl=float(last["Close"]-atrsl_m); tp=float(last["Close"]+atrtp_m)
        else: sl=float(last["Close"]+atrsl_m); tp=float(last["Close"]-atrtp_m)
        risk=abs(float(last["Close"])-sl); reward=abs(tp-float(last["Close"])); net_r=(reward/risk if risk>0 else 0)-spec["friction"]
        if net_r<1.5: return {"signal":"NO_TRADE","reason":f"FRICTION_KILL:{net_r:.2f}","score":0}
        return {"signal":sig,"score":int(min(78+(10 if adx>28 else 0),99)),"entry":float(last["Close"]),"sl":float(sl),"tp":float(tp),"atr":atr,"adx":adx,"regime":regime_m,"regime_h1":regime_h1,"confluence":f"H1:{regime_h1} + M15:{regime_m}","net_r":round(float(net_r),2),"reason":"OK_V22_LIVE"}
    except Exception as e: return {"signal":"NO_TRADE","reason":f"ENGINE_ERR:{type(e).__name__}","score":0}


def run_backtest(df, symbol, sl_mult=1.2, tp_mult=2.8):
    try:
        spec = MARKETS[symbol]; dfi = add_ind(df.copy()); dfi = dfi[~dfi.index.duplicated(keep="last")].sort_index()
        balance=1000.0; peak=balance; max_dd=0.0; trades=[]; equity=[balance]; open_t=None
        for i in range(100, len(dfi)):
            if open_t is not None:
                bar=dfi.iloc[i]; exit_p=None; res=None
                if open_t["side"]=="BUY":
                    if bar["Low"]<=open_t["sl"]: exit_p,res=open_t["sl"],"LOSS"
                    elif bar["High"]>=open_t["tp"]: exit_p,res=open_t["tp"],"WIN"
                else:
                    if bar["High"]>=open_t["sl"]: exit_p,res=open_t["sl"],"LOSS"
                    elif bar["Low"]
