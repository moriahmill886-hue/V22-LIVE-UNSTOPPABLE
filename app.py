# OMEGA V23 - WITH TIMEFRAME + LIVE CHART
import os, json, hashlib, urllib.request, urllib.parse
from datetime import datetime
import numpy as np
import pandas as pd
import pytz
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


st.set_page_config(page_title="OMEGA V23 LIVE", layout="wide", page_icon="🌊")
LAGOS_TZ = pytz.timezone("Africa/Lagos")


MARKETS = {
    "EURUSD": {"td": "EUR/USD", "yf": "EURUSD=X", "friction": 0.06},
    "GBPUSD": {"td": "GBP/USD", "yf": "GBPUSD=X", "friction": 0.07},
    "XAUUSD": {"td": "XAU/USD", "yf": "GC=F", "friction": 0.08},
    "BTCUSD": {"td": "BTC/USD", "yf": "BTC-USD", "friction": 0.12},
    "NAS100": {"td": "NDX", "yf": "^NDX", "friction": 0.08},
}
TFS = {"15m": "15min", "1h": "1h", "4h": "4h"}


def get_key(name):
    try:
        v = st.secrets.get(name, "")
    except Exception:
        v = ""
    return str(v or os.getenv(name, "")).strip()


def make_demo(symbol="GBPUSD", n=320, tf="15m"):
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
    if tf == "1h":
        freq = "1h"
    if tf == "4h":
        freq = "4h"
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
    interval = TFS.get(tf, "15min")
    try:
        params = urllib.parse.urlencode({"symbol": spec["td"], "interval": interval, "outputsize": 320, "timezone": "UTC", "apikey": api_key})
        url = "https://api.twelvedata.com/time_series?" + params
        req = urllib.request.Request(url, headers={"User-Agent": "OMEGA-V23"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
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
        interval = "15m"
        if tf == "1h":
            period = "180d"
            interval = "1h"
        if tf == "4h":
            period = "180d"
            interval = "1h"
        raw = yf.download(spec["yf"], period=period, interval=interval, progress=False, auto_adjust=False, threads=False)
        if raw is None or raw.empty:
            return None, "YF_EMPTY"
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = sanitize(raw)
        if df is None:
            return None, "YF_SCHEMA"
        if tf == "4h":
            df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        return df, "LIVE_YAHOO"
    except Exception:
        return None, "YF_ERR"


@st.cache_data(ttl=120, show_spinner=False)
def load_v23(symbol, tf, api_key_hash):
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


def evaluate(df_main, df_confirm, symbol):
    try:
        if df_main is None or len(df_main) < 50:
            return {"signal": "NO_TRADE", "reason": "MAIN_SHORT", "score": 0}
        df_m = add_ind(df_main)
        regime_m = get_regime(df_m)
        regime_c = "UNKNOWN"
        if df_confirm is not None:
            regime_c = get_regime(add_ind(df_confirm))
        if regime_m in ("CHOP_DO_NOT_TRADE", "RANGE", "NO_DATA"):
            return {"signal": "NO_TRADE", "reason": "REGIME_" + regime_m, "score": 0, "regime": regime_m, "regime_h1": regime_c}
        up = regime_m == "UPTREND" and regime_c in ("UPTREND", "UNKNOWN")
        down = regime_m == "DOWNTREND" and regime_c in ("DOWNTREND", "UNKNOWN")
        if not up and not down:
            return {"signal": "NO_TRADE", "reason": "NO_CONFLUENCE", "score": 0, "regime": regime_m, "regime_h1": regime_c}
        last = df_m.iloc[-1]
        atr = float(last["ATR"]) if pd.notna(last["ATR"]) else 0
        adx = float(last["ADX"]) if pd.notna(last["ADX"]) else 0
        if atr <= 0:
            return {"signal": "NO_TRADE", "reason": "ATR_ZERO", "score": 0}
        spec = MARKETS[symbol]
        rh = df_m["High"].iloc[-20:-1].max()
        rl = df_m["Low"].iloc[-20:-1].min()
        sig = "NO_TRADE"
        if up and last["Close"] > rh:
            sig = "BUY"
        if down and last["Close"] < rl:
            sig = "SELL"
        if sig == "NO_TRADE":
            return {"signal": "NO_TRADE", "reason": "NO_RETEST", "score": 0, "regime": regime_m, "regime_h1": regime_c}
        sl_m = 1.0
        tp_m = 2.2
        if adx >= 30:
            sl_m = 1.4
            tp_m = 2.8
        entry = float(last["Close"])
        if sig == "BUY":
            sl = entry - atr * sl_m
            tp = entry + atr * tp_m
        else:
            sl = entry + atr * sl_m
            tp = entry - atr * tp_m
        risk = abs(entry - sl)
        reward = abs(tp - entry)
        net_r = 0
        if risk > 0:
            net_r = (reward / risk) - spec["friction"]
        if net_r < 1.5:
            return {"signal": "NO_TRADE", "reason": "FRICTION_KILL", "score": 0}
        score = 78
        if adx > 28:
            score = 88
        return {"signal": sig, "score": score, "entry": entry, "sl": float(sl), "tp": float(tp), "atr": atr, "adx": adx, "regime": regime_m, "regime_h1": regime_c, "net_r": round(float(net_r), 2), "reason": "OK_V23_LIVE"}
    except Exception:
        return {"signal": "NO_TRADE", "reason": "ENGINE_ERR", "score": 0}


def draw_chart(df, symbol, tf, result):
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0a0f1e")
    ax.set_facecolor("#0a0f1e")
    d = add_ind(df.tail(120))
    x = range(len(d))
    for i in x:
        o = d["Open"].iloc[i]
        c = d["Close"].iloc[i]
        h = d["High"].iloc[i]
        l = d["Low"].iloc[i]
        col = "#00ff88" if c >= o else "#ff3355"
        ax.plot([i, i], [l, h], color=col, linewidth=1)
        ax.plot([i, i], [o, c], color=col, linewidth=3)
    ax.plot(x, d["EMA50"], color="#ffcc00", linewidth=1, label="EMA50")
    ax.plot(x, d["EMA200"], color="#00ccff", linewidth=1, label="EMA200")
    if result and "entry" in result:
        ax.axhline(result["entry"], color="white", linestyle="--", linewidth=1)
        ax.axhline(result["sl"], color="#ff3355", linestyle="--", linewidth=1)
        ax.axhline(result["tp"], color="#00ff88", linestyle="--", linewidth=1)
    ax.set_title(symbol + " " + tf + " LIVE | Last: " + str(round(float(d["Close"].iloc[-1]), 5)), color="white")
    ax.tick_params(colors="white", labelsize=8)
    ax.legend(facecolor="#0a0f1e", labelcolor="white", fontsize=8)
    ax.grid(True, alpha=0.15)
    plt.tight_layout()
    return fig


# ===== SIDEBAR LIKE V9 =====
st.sidebar.title("⚙️ GOD SETTINGS")
sym = st.sidebar.selectbox("Symbol", list(MARKETS.keys()), index=1)
tf = st.sidebar.selectbox("Timeframe", ["15m", "1h", "4h"], index=0)
st.sidebar.caption("15m = fast, 1h = confirm, 4h = big trend")
api_key = get_key("TWELVE_DATA_API_KEY")
if api_key:
    st.sidebar.success("🔑 LIVE MODE ACTIVE")
else:
    st.sidebar.warning("No Key - Yahoo / Demo")


st.title("🌊 OMEGA V23 - LIVE CHART + SCAN")
st.caption("V23 | Pick Symbol + Timeframe for left, chart go follow am")


if st.sidebar.button("🎯 SCAN LIVE SETUP", type="primary", use_container_width=True):
    with st.spinner("Fetching LIVE price..."):
        api_hash = hashlib.md5(api_key.encode()).hexdigest()[:8] if api_key else "nokey"
        confirm_tf = "1h"
        if tf == "15m":
            confirm_tf = "1h"
        if tf == "1h":
            confirm_tf = "4h"
        if tf == "4h":
            confirm_tf = "4h"
        df_main, src_main, _ = load_v23(sym, tf, api_hash)
        if confirm_tf == tf:
            df_conf = df_main
            src_conf = src_main
        else:
            df_conf, src_conf, _ = load_v23(sym, confirm_tf, api_hash)
        st.caption("Main: " + tf + " Source: " + src_main + " | Confirm: " + confirm_tf + " Source: " + src_conf + " | Bars: " + str(len(df_main)))
        if "LIVE" in src_main:
            st.success("🟢 LIVE PRICE - " + sym + " " + tf)
        if "DEMO" in src_main:
            st.info("🟡 DEMO DATA")
        result = evaluate(df_main, df_conf, sym)
        st.json(result)
        fig = draw_chart(df_main, sym, tf, result)
        st.pyplot(fig)
        plt.close(fig)
        if result["signal"] == "BUY" or result["signal"] == "SELL":
            st.success("🎯 " + result["signal"] + " @ " + str(round(result["entry"], 5)) + " | SL " + str(round(result["sl"], 5)) + " | TP " + str(round(result["tp"], 5)))
        else:
            st.info("No Trade: " + result["reason"] + " - Patience is godly.")
else:
    st.info("👈 For left, pick Symbol + Timeframe, then press SCAN LIVE SETUP. Chart go show for here.")


st.divider()
st.caption("V23 - 15m confirm with 1h, 1h confirm with 4h. Past performance does not guarantee future results.")
