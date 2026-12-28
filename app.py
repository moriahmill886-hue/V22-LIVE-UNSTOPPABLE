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
            return {"signal": "NO_TRADE", "reason": "NO_RETEST", "score": 0}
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
        return {"signal": sig, "score": score, "entry": entry, "sl": float(sl), "tp": float(tp), "atr": atr, "adx": adx, "regime": regime_m, "regime_h1": regime_h1, "net_r": round(float(net_r), 2), "reason": "OK_V22_LIVE"}
    except Exception as e:
        return {"signal": "NO_TRADE", "reason": "ENGINE_ERR", "score": 0}


def run_backtest(df, symbol):
    try:
        spec = MARKETS[symbol]
        dfi = add_ind(df.copy())
        dfi = dfi[~dfi.index.duplicated(keep="last")].sort_index()
        balance = 1000.0
        peak = balance
        max_dd = 0.0
        trades = []
        equity = [balance]
        open_t = None
        for i in range(100, len(dfi)):
            if open_t is not None:
                bar = dfi.iloc[i]
                exit_p = None
                res = None
                if open_t["side"] == "BUY":
                    if bar["Low"] <= open_t["sl"]:
                        exit_p = open_t["sl"]
                        res = "LOSS"
                    else:
                        if bar["High"] >= open_t["tp"]:
                            exit_p = open_t["tp"]
                            res = "WIN"
                if open_t["side"] == "SELL":
                    if bar["High"] >= open_t["sl"]:
                        exit_p = open_t["sl"]
                        res = "LOSS"
                    else:
                        if bar["Low"] <= open_t["tp"]:
                            exit_p = open_t["tp"]
                            res = "WIN"
                if exit_p is not None:
                    if res == "WIN":
                        pnl_r = abs(open_t["tp"] - open_t["entry"]) / abs(open_t["entry"] - open_t["sl"]) - spec["friction"]
                    else:
                        pnl_r = -1.0 - spec["friction"]
                    pnl_money = pnl_r * open_t["risk_money"] - 3.0
                    balance = balance + pnl_money
                    if balance > peak:
                        peak = balance
                    dd = 0
                    if peak > 0:
                        dd = (peak - balance) / peak * 100
                    if dd > max_dd:
                        max_dd = dd
                    trades.append({"time": str(dfi.index[i])[:16], "side": open_t["side"], "entry": round(open_t["entry"], 5), "exit": round(float(exit_p), 5), "result": res, "pnl_r": round(float(pnl_r), 2), "balance": round(float(balance), 2)})
                    equity.append(balance)
                    open_t = None
                    if dd >= 15:
                        break
                continue
            window = dfi.iloc[:i+1]
            if len(window) > 320:
                window = window.iloc[-320:]
            regime = get_regime(add_ind(window))
            if regime != "UPTREND" and regime != "DOWNTREND":
                continue
            last = window.iloc[-1]
            atr = 0
            if "ATR" in window.columns and pd.notna(last["ATR"]):
                atr = float(last["ATR"])
            if atr <= 0:
                continue
            rh = window["High"].iloc[-20:-1].max()
            rl = window["Low"].iloc[-20:-1].min()
            sig = "NO_TRADE"
            if regime == "UPTREND" and last["Close"] > rh:
                sig = "BUY"
            if regime == "DOWNTREND" and last["Close"] < rl:
                sig = "SELL"
            if sig == "NO_TRADE":
                continue
            entry2 = float(last["Close"])
            if sig == "BUY":
                sl2 = entry2 - atr * 1.2
                tp2 = entry2 + atr * 2.8
            else:
                sl2 = entry2 + atr * 1.2
                tp2 = entry2 - atr * 2.8
            open_t = {"side": sig, "entry": entry2, "sl": sl2, "tp": tp2, "risk_money": balance * 0.01}
        if not trades:
            return {"metrics": {"total_trades": 0, "verdict": "NO TRADES - SNIPER PATIENT"}, "trades": [], "equity": equity}
        dft = pd.DataFrame(trades)
        wins = dft[dft["result"] == "WIN"]
        losses = dft[dft["result"] == "LOSS"]
        pf = 999.0
        if len(losses) > 0 and abs(losses["pnl_r"].sum()) > 0:
            pf = wins["pnl_r"].sum() / abs(losses["pnl_r"].sum())
        metrics = {"total_trades": len(dft), "win_rate_pct": round(len(wins) / len(dft) * 100, 2), "profit_factor": round(float(pf), 2), "expectancy_r": round(float(dft["pnl_r"].mean()), 3), "max_drawdown_pct": round(float(max_dd), 2), "final_balance": round(float(balance), 2), "return_pct": round((balance - 1000) / 10, 2), "verdict": "PASS" if dft["pnl_r"].mean() > 0 else "FAIL"}
        return {"metrics": metrics, "trades": trades, "equity": equity}
    except Exception as e:
        return {"metrics": {"error": str(e)}, "trades": [], "equity": [1000]}


st.title("🌊 OMEGA V22 - LIVE & UNSTOPPABLE")
st.caption("V22 FIXED | TwelveData LIVE First | Built for Mish - Kano")
api_key = get_key("TWELVE_DATA_API_KEY")
if api_key:
    st.success("🔑 TwelveData Key Found - LIVE MODE ACTIVE")
else:
    st.warning("⚠️ No TwelveData Key in Secrets - App will use Yahoo / Demo. Add key for real LIVE price.")
sym = st.selectbox("Pair", list(MARKETS.keys()), index=1)
col_a, col_b = st.columns(2)
with col_a:
    if st.button("🎯 SCAN LIVE SETUP", type="primary", use_container_width=True):
        with st.spinner("Fetching LIVE price from TwelveData..."):
            api_hash = hashlib.md5(api_key.encode()).hexdigest()[:8] if api_key else "nokey"
            df_m15, src_m15, live_m15 = load_v22(sym, "15m", api_hash)
            df_h1, src_h1, live_h1 = load_v22(sym, "1h", api_hash)
            st.caption("M15 Source: " + src_m15 + " | H1 Source: " + src_h1 + " | Bars: " + str(len(df_m15)))
            if "LIVE" in src_m15:
                st.success("🟢 LIVE PRICE - Real market data")
            if "DEMO" in src_m15:
                st.info("🟡 DEMO DATA - Add TwelveData key for LIVE")
            result = evaluate(df_m15, df_h1, sym)
            st.json(result)
            if result["signal"] == "BUY" or result["signal"] == "SELL":
                st.success("🎯 " + result["signal"] + " @ " + str(round(result["entry"], 5)) + " | SL " + str(round(result["sl"], 5)) + " | TP " + str(round(result["tp"], 5)))
            else:
                st.info("No Trade: " + result["reason"] + " - Patience is godly.")
with col_b:
    if st.button("📊 RUN BACKTEST", use_container_width=True):
        with st.spinner("Running backtest..."):
            api_hash = hashlib.md5(api_key.encode()).hexdigest()[:8] if api_key else "nokey"
            df_bt, src_bt, _ = load_v22("GBPUSD", "1h", api_hash)
            res = run_backtest(df_bt, "GBPUSD")
            st.json(res["metrics"])
            st.text("Equity Last 5: " + str(res["equity"][-5:]))
            if res["trades"]:
                st.text(pd.DataFrame(res["trades"]).tail(15).to_string())
st.divider()
st.header("🔑 How To Go LIVE In 2 Minutes")
st.markdown("1. Go to twelvedata.com -> Sign Up Free -> Copy API Key. 2. In Streamlit Cloud -> Settings -> Secrets -> Paste TWELVE_DATA_API_KEY. 3. Save -> App go reboot -> You go see LIVE_TWELVEDATA.")
st.caption("V22 - Fail-safe: TwelveData -> Yahoo -> Demo. Past performance does not guarantee future results.")
