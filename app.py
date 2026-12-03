import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import streamlit as st
from xgboost import XGBClassifier, XGBRegressor
import yfinance as yf


# ==============================================================================
# 1. PAGE CONFIGURATION & SESSION STATE INITIALIZATION
# ==============================================================================
st.set_page_config(
    page_title="ApexQuant Terminal | AI Quantitative Trading Research",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_WATCHLIST = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "JPM"]
BENCHMARK_TICKERS = {
    "S&P 500": "^GSPC",
    "Nasdaq Composite": "^IXIC",
    "Dow Jones Industrial": "^DJI",
}
NAV_SECTIONS = [
    "1. Market Overview",
    "2. Stock Analysis",
    "3. Technical Indicators",
    "4. AI Trading Signals",
    "5. Strategy Builder",
    "6. Backtesting Lab",
    "7. Portfolio Optimization",
    "8. Risk Analytics",
    "9. Predictive Analytics",
    "10. Strategy Comparison",
    "11. Paper Trading",
    "12. Settings",
]


def init_session_state() -> None:
    """Initialize session state defaults for UI, portfolio, simulator, and backtests."""
    defaults = {
        "nav_page": "1. Market Overview",
        "theme_mode": "Dark Terminal",
        "demo_mode": False,
        "risk_free_rate": 0.04,
        "default_fee_bps": 10.0,
        "default_slippage_bps": 5.0,
        "watchlist": list(DEFAULT_WATCHLIST),
        "selected_ticker": "NVDA",
        "selected_benchmark": "S&P 500",
        "paper_cash": 100000.0,
        "paper_initial_cash": 100000.0,
        "paper_holdings": {},  # ticker -> {"shares": float, "avg_cost": float}
        "paper_trades": [],  # list of dicts
        "saved_backtests": {},  # strategy_label -> result dict
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ==============================================================================
# 2. DESIGN SYSTEM, THEME CSS & ANIMATED UI COMPONENTS
# ==============================================================================
def inject_custom_css(theme_mode: str) -> None:
    """Inject modern institutional fintech styling, gradients, cards, and animations."""
    is_dark = theme_mode == "Dark Terminal"

    if is_dark:
        bg_primary = "#070b14"
        bg_secondary = "#0e1626"
        bg_card = "rgba(17, 27, 46, 0.86)"
        bg_card_hover = "rgba(24, 38, 65, 0.96)"
        border_color = "rgba(99, 179, 237, 0.18)"
        text_primary = "#f1f5f9"
        text_muted = "#94a3b8"
        accent_cyan = "#00e5ff"
        accent_purple = "#8b5cf6"
        accent_green = "#10b981"
        accent_red = "#f43f5e"
        accent_amber = "#f59e0b"
        hero_gradient = "linear-gradient(125deg, #0d1b2a 0%, #1b263b 45%, #241744 100%)"
    else:
        bg_primary = "#f4f7fb"
        bg_secondary = "#ffffff"
        bg_card = "rgba(255, 255, 255, 0.92)"
        bg_card_hover = "rgba(248, 250, 252, 1.0)"
        border_color = "rgba(15, 23, 42, 0.10)"
        text_primary = "#0f172a"
        text_muted = "#475569"
        accent_cyan = "#0284c7"
        accent_purple = "#7c3aed"
        accent_green = "#059669"
        accent_red = "#e11d48"
        accent_amber = "#d97706"
        hero_gradient = "linear-gradient(125deg, #e0f2fe 0%, #eef2ff 50%, #f3e8ff 100%)"

    st.markdown(
        f"""
        <style>
        @keyframes fadeSlideUp {{
            0% {{ opacity: 0; transform: translateY(10px); }}
            100% {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(0, 229, 255, 0.25); }}
            50% {{ box-shadow: 0 0 18px 2px rgba(139, 92, 246, 0.28); }}
        }}
        @keyframes shimmerBar {{
            0% {{ background-position: -200% 0; }}
            100% {{ background-position: 200% 0; }}
        }}

        .stApp {{
            background-color: {bg_primary};
            color: {text_primary};
        }}
        section[data-testid="stSidebar"] {{
            background: {bg_secondary};
            border-right: 1px solid {border_color};
        }}
        .aq-hero {{
            background: {hero_gradient};
            border: 1px solid {border_color};
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.1rem;
            animation: fadeSlideUp 0.45s ease-out;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18);
        }}
        .aq-hero-title {{
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, {accent_cyan}, {accent_purple}, {accent_green});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }}
        .aq-hero-sub {{
            color: {text_muted};
            font-size: 0.92rem;
            margin-top: 0.35rem;
        }}
        .aq-card {{
            background: {bg_card};
            border: 1px solid {border_color};
            border-radius: 14px;
            padding: 1rem 1.15rem;
            transition: transform 0.22s ease, box-shadow 0.22s ease, background 0.22s ease, border-color 0.22s ease;
            animation: fadeSlideUp 0.4s ease-out;
            backdrop-filter: blur(10px);
            margin-bottom: 0.65rem;
        }}
        .aq-card:hover {{
            transform: translateY(-3px);
            background: {bg_card_hover};
            border-color: {accent_cyan};
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.22);
        }}
        .aq-kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            font-weight: 600;
        }}
        .aq-kpi-value {{
            font-size: 1.45rem;
            font-weight: 800;
            color: {text_primary};
            margin: 0.2rem 0;
            font-variant-numeric: tabular-nums;
        }}
        .aq-delta-pos {{
            color: {accent_green};
            font-size: 0.85rem;
            font-weight: 700;
        }}
        .aq-delta-neg {{
            color: {accent_red};
            font-size: 0.85rem;
            font-weight: 700;
        }}
        .aq-delta-neu {{
            color: {accent_amber};
            font-size: 0.85rem;
            font-weight: 700;
        }}
        .aq-badge-buy {{
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background: rgba(16, 185, 129, 0.18);
            color: {accent_green};
            border: 1px solid rgba(16, 185, 129, 0.45);
            font-weight: 700;
            font-size: 0.82rem;
            animation: pulseGlow 2.6s infinite;
        }}
        .aq-badge-sell {{
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background: rgba(244, 63, 94, 0.18);
            color: {accent_red};
            border: 1px solid rgba(244, 63, 94, 0.45);
            font-weight: 700;
            font-size: 0.82rem;
        }}
        .aq-badge-hold {{
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background: rgba(245, 158, 11, 0.18);
            color: {accent_amber};
            border: 1px solid rgba(245, 158, 11, 0.45);
            font-weight: 700;
            font-size: 0.82rem;
        }}
        .aq-progress-wrap {{
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.2);
            overflow: hidden;
            margin-top: 0.35rem;
        }}
        .aq-progress-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, {accent_cyan}, {accent_purple});
            background-size: 200% 100%;
            animation: shimmerBar 2.8s linear infinite;
            transition: width 0.4s ease;
        }}
        .aq-disclaimer {{
            border-left: 4px solid {accent_amber};
            background: {bg_card};
            padding: 0.75rem 1rem;
            border-radius: 8px;
            font-size: 0.84rem;
            color: {text_muted};
            margin-top: 0.8rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badge_text: str = "QUANT RESEARCH ENGINE") -> None:
    """Render an animated gradient header banner."""
    st.markdown(
        f"""
        <div class="aq-hero">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <h1 class="aq-hero-title">{title}</h1>
                    <p class="aq-hero-sub">{subtitle}</p>
                </div>
                <span class="aq-badge-hold">{badge_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", sentiment: str = "neutral") -> None:
    """Render an animated metric card with directional delta styling."""
    delta_cls = (
        "aq-delta-pos"
        if sentiment == "pos"
        else "aq-delta-neg"
        if sentiment == "neg"
        else "aq-delta-neu"
    )
    delta_html = f'<div class="{delta_cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="aq-card">
            <div class="aq-kpi-label">{label}</div>
            <div class="aq-kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_signal_badge(signal: str) -> str:
    """Return HTML pill badge for BUY / SELL / HOLD signals."""
    s = signal.upper()
    if "BUY" in s:
        return f'<span class="aq-badge-buy">▲ {signal}</span>'
    if "SELL" in s:
        return f'<span class="aq-badge-sell">▼ {signal}</span>'
    return f'<span class="aq-badge-hold">◆ {signal}</span>'


def render_progress_bar(pct: float, label: str = "") -> None:
    """Render an animated gradient progress indicator clamped between 0 and 100."""
    clamped = max(0.0, min(100.0, float(pct)))
    caption = f'<div class="aq-kpi-label" style="margin-top:0.25rem;">{label}: {clamped:.1f}%</div>' if label else ""
    st.markdown(
        f"""
        <div class="aq-progress-wrap">
            <div class="aq-progress-fill" style="width:{clamped:.1f}%;"></div>
        </div>
        {caption}
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Render a consistent financial risk and research-only disclaimer."""
    st.markdown(
        """
        <div class="aq-disclaimer">
            <strong>Research &amp; Risk Notice:</strong> Signals, forecasts, optimization weights, and backtest results
            are generated from historical market data or fallback simulations for research purposes only. They do not
            guarantee future performance or constitute personalized financial or investment advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_plotly_template() -> str:
    """Return Plotly template matching active theme."""
    return "plotly_dark" if st.session_state.theme_mode == "Dark Terminal" else "plotly_white"


# ==============================================================================
# 3. MARKET DATA ENGINE (LIVE YFINANCE + DETERMINISTIC FALLBACK / DEMO DATA)
# ==============================================================================
SEED_PRICES = {
    "AAPL": 232.0,
    "MSFT": 438.0,
    "NVDA": 142.0,
    "GOOGL": 178.0,
    "AMZN": 212.0,
    "META": 595.0,
    "TSLA": 345.0,
    "JPM": 244.0,
    "^GSPC": 5980.0,
    "^IXIC": 19250.0,
    "^DJI": 44600.0,
}


def generate_fallback_ohlcv(ticker: str, start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    """Generate realistic, deterministic geometric Brownian motion + regime OHLCV data when offline/fallback is used."""
    dates = pd.bdate_range(start=start_date, end=end_date)
    if len(dates) < 30:
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=365)

    seed_val = sum(ord(c) * (idx + 1) for idx, c in enumerate(ticker.upper())) % (2**31 - 1)
    rng = np.random.default_rng(seed_val)

    base_price = SEED_PRICES.get(ticker.upper(), 120.0 + (seed_val % 180))
    n = len(dates)
    dt = 1.0 / 252.0

    # Smooth regime drift and stochastic volatility
    regime_wave = np.sin(np.linspace(0, 3.5 * np.pi, n))
    drift = 0.11 + 0.06 * regime_wave
    vol = 0.22 + 0.08 * np.maximum(0.0, -regime_wave)

    shocks = rng.standard_normal(n)
    log_returns = (drift - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * shocks
    close = base_price * np.exp(np.cumsum(log_returns))
    close = np.maximum(close, 1.0)

    open_px = np.roll(close, 1)
    open_px[0] = base_price * (1.0 - 0.005 * shocks[0])

    intraday_spread = np.abs(rng.normal(0.011, 0.006, size=n)) * close
    high = np.maximum(open_px, close) + intraday_spread * rng.uniform(0.4, 1.1, size=n)
    low = np.minimum(open_px, close) - intraday_spread * rng.uniform(0.4, 1.1, size=n)
    low = np.maximum(low, 0.5)

    base_vol = 28_000_000 if not ticker.startswith("^") else 250_000_000
    vol_noise = rng.lognormal(mean=0.0, sigma=0.35, size=n)
    price_surge = 1.0 + 2.5 * np.abs(log_returns)
    volume = (base_vol * vol_noise * price_surge).astype(np.int64)

    df = pd.DataFrame(
        {
            "Open": open_px,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean MultiIndex columns, timezone info, missing values, and ensure numeric OHLCV."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    rename_map = {c: str(c).strip().capitalize() for c in out.columns}
    out = out.rename(columns=rename_map)

    if "Close" not in out.columns and "Adj close" in out.columns:
        out["Close"] = out["Adj close"]

    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in out.columns:
            return pd.DataFrame()
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out[required].dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0).clip(lower=0).astype(np.int64)

    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ohlcv_data(
    ticker: str,
    start_str: str,
    end_str: str,
    force_demo: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """
    Fetch historical OHLCV data via yfinance with automatic fallback to synthetic market data.
    Returns (dataframe, source_label).
    """
    clean_ticker = (ticker or "AAPL").strip().upper()
    start_ts = pd.to_datetime(start_str)
    end_ts = pd.to_datetime(end_str)

    if start_ts >= end_ts:
        start_ts = end_ts - pd.Timedelta(days=365)

    if force_demo:
        return generate_fallback_ohlcv(clean_ticker, start_ts, end_ts), "Demo / Simulated Data"

    try:
        yf_end = end_ts + pd.Timedelta(days=1)
        raw = yf.download(
            clean_ticker,
            start=start_ts.strftime("%Y-%m-%d"),
            end=yf_end.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        norm = _normalize_ohlcv_df(raw)
        if not norm.empty and len(norm) >= 20:
            return norm, "Yahoo Finance (Live / Historical)"
    except Exception:
        pass

    fallback = generate_fallback_ohlcv(clean_ticker, start_ts, end_ts)
    return fallback, "Fallback Market Simulation (Offline / Rate-Limited)"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_multi_asset_closes(
    tickers: Tuple[str, ...],
    start_str: str,
    end_str: str,
    force_demo: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """Fetch aligned close prices for multiple tickers for portfolio & correlation analysis."""
    unique_tickers = []
    for t in tickers:
        u = (t or "").strip().upper()
        if u and u not in unique_tickers:
            unique_tickers.append(u)

    if not unique_tickers:
        unique_tickers = ["AAPL", "MSFT", "NVDA"]

    series_map: Dict[str, pd.Series] = {}
    sources = set()

    for t in unique_tickers:
        df, src = fetch_ohlcv_data(t, start_str, end_str, force_demo=force_demo)
        sources.add(src)
        if not df.empty:
            series_map[t] = df["Close"]

    if not series_map:
        return pd.DataFrame(), "Unavailable"

    prices_df = pd.DataFrame(series_map).sort_index().ffill().bfill().dropna(how="all")
    source_summary = ", ".join(sorted(sources))
    return prices_df, source_summary


def enrich_market_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add daily return, log return, rolling annualized volatility, and cumulative return."""
    out = df.copy()
    out["Return"] = out["Close"].pct_change().fillna(0.0)
    out["Log_Return"] = np.log(out["Close"] / out["Close"].shift(1)).fillna(0.0)
    out["Volatility_20D"] = out["Return"].rolling(20).std() * math.sqrt(252.0)
    out["Cum_Return"] = (out["Close"] / out["Close"].iloc[0]) - 1.0
    return out


# ==============================================================================
# 4. TECHNICAL INDICATORS & SIGNAL GENERATOR
# ==============================================================================
def compute_indicators(
    df: pd.DataFrame,
    sma_fast: int = 20,
    sma_slow: int = 50,
    ema_fast: int = 12,
    ema_slow: int = 26,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    bb_period: int = 20,
    bb_std: float = 2.0,
    atr_period: int = 14,
    stoch_k: int = 14,
    stoch_d: int = 3,
    adx_period: int = 14,
) -> pd.DataFrame:
    """Compute SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, VWAP, and ADX."""
    d = df.copy()
    close = d["Close"]
    high = d["High"]
    low = d["Low"]
    volume = d["Volume"].replace(0, np.nan)

    # SMA & EMA
    d["SMA_Fast"] = close.rolling(sma_fast, min_periods=1).mean()
    d["SMA_Slow"] = close.rolling(sma_slow, min_periods=1).mean()
    d["EMA_Fast"] = close.ewm(span=ema_fast, adjust=False).mean()
    d["EMA_Slow"] = close.ewm(span=ema_slow, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    d["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD
    ema_m_fast = close.ewm(span=macd_fast, adjust=False).mean()
    ema_m_slow = close.ewm(span=macd_slow, adjust=False).mean()
    d["MACD"] = ema_m_fast - ema_m_slow
    d["MACD_Signal"] = d["MACD"].ewm(span=macd_signal, adjust=False).mean()
    d["MACD_Hist"] = d["MACD"] - d["MACD_Signal"]

    # Bollinger Bands
    d["BB_Mid"] = close.rolling(bb_period, min_periods=1).mean()
    bb_rolling_std = close.rolling(bb_period, min_periods=1).std().fillna(0.0)
    d["BB_Upper"] = d["BB_Mid"] + bb_std * bb_rolling_std
    d["BB_Lower"] = d["BB_Mid"] - bb_std * bb_rolling_std

    # ATR
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1.0 / atr_period, min_periods=1, adjust=False).mean()

    # Stochastic Oscillator (%K and %D)
    lowest_low = low.rolling(stoch_k, min_periods=1).min()
    highest_high = high.rolling(stoch_k, min_periods=1).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    d["Stoch_K"] = (((close - lowest_low) / denom) * 100.0).fillna(50.0)
    d["Stoch_D"] = d["Stoch_K"].rolling(stoch_d, min_periods=1).mean()

    # Cumulative / Rolling VWAP (20-day anchor & full-window cumulative)
    typical_price = (high + low + close) / 3.0
    tp_vol = (typical_price * volume.fillna(1.0)).cumsum()
    cum_vol = volume.fillna(1.0).cumsum().replace(0.0, np.nan)
    d["VWAP"] = (tp_vol / cum_vol).bfill()

    # ADX (+DI, -DI, ADX)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_smooth = tr.ewm(alpha=1.0 / adx_period, min_periods=1, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=d.index).ewm(
        alpha=1.0 / adx_period, min_periods=1, adjust=False
    ).mean() / atr_smooth
    minus_di = 100.0 * pd.Series(minus_dm, index=d.index).ewm(
        alpha=1.0 / adx_period, min_periods=1, adjust=False
    ).mean() / atr_smooth
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    d["Plus_DI"] = plus_di.fillna(0.0)
    d["Minus_DI"] = minus_di.fillna(0.0)
    d["ADX"] = dx.ewm(alpha=1.0 / adx_period, min_periods=1, adjust=False).mean()

    return d


def compute_fibonacci_levels(df: pd.DataFrame) -> Dict[str, float]:
    """Compute Fibonacci retracement levels between window swing high and swing low."""
    swing_high = float(df["High"].max())
    swing_low = float(df["Low"].min())
    diff = swing_high - swing_low
    return {
        "0.0% (Swing High)": swing_high,
        "23.6%": swing_high - 0.236 * diff,
        "38.2%": swing_high - 0.382 * diff,
        "50.0%": swing_high - 0.500 * diff,
        "61.8% (Golden)": swing_high - 0.618 * diff,
        "78.6%": swing_high - 0.786 * diff,
        "100.0% (Swing Low)": swing_low,
    }


def detect_support_resistance(df: pd.DataFrame, window: int = 5, tolerance_pct: float = 0.015) -> Dict[str, List[float]]:
    """Identify local pivot supports and resistances and cluster nearby levels."""
    highs = df["High"].values
    lows = df["Low"].values
    raw_res = []
    raw_sup = []

    for i in range(window, len(df) - window):
        if highs[i] == np.max(highs[i - window : i + window + 1]):
            raw_res.append(float(highs[i]))
        if lows[i] == np.min(lows[i - window : i + window + 1]):
            raw_sup.append(float(lows[i]))

    if not raw_res:
        raw_res = [float(df["High"].quantile(0.90)), float(df["High"].max())]
    if not raw_sup:
        raw_sup = [float(df["Low"].quantile(0.10)), float(df["Low"].min())]

    def cluster_levels(levels: List[float]) -> List[float]:
        levels_sorted = sorted(levels)
        clustered: List[List[float]] = []
        for lvl in levels_sorted:
            if not clustered:
                clustered.append([lvl])
            else:
                ref = float(np.mean(clustered[-1]))
                if abs(lvl - ref) / max(ref, 1e-6) <= tolerance_pct:
                    clustered[-1].append(lvl)
                else:
                    clustered.append([lvl])
        return [round(float(np.mean(grp)), 2) for grp in clustered[-4:]]

    return {
        "supports": cluster_levels(raw_sup),
        "resistances": cluster_levels(raw_res),
    }


def generate_indicator_signal_table(ind_df: pd.DataFrame) -> pd.DataFrame:
    """Generate rule-based Buy / Sell / Hold signals across core technical indicators."""
    latest = ind_df.iloc[-1]
    prev = ind_df.iloc[-2] if len(ind_df) > 1 else latest

    rows = []

    # 1. SMA Crossover
    sma_sig = "BUY" if latest["SMA_Fast"] > latest["SMA_Slow"] else "SELL"
    if abs(latest["SMA_Fast"] - latest["SMA_Slow"]) / max(latest["Close"], 1e-6) < 0.002:
        sma_sig = "HOLD"
    rows.append(
        {
            "Indicator": "SMA Crossover",
            "Current Reading": f"Fast {latest['SMA_Fast']:.2f} / Slow {latest['SMA_Slow']:.2f}",
            "Signal": sma_sig,
            "Rule Logic": "Fast SMA above Slow SMA signals upward trend; below signals bearish bias.",
        }
    )

    # 2. EMA Trend
    ema_sig = "BUY" if latest["EMA_Fast"] > latest["EMA_Slow"] else "SELL"
    rows.append(
        {
            "Indicator": "EMA Trend",
            "Current Reading": f"EMA12 {latest['EMA_Fast']:.2f} / EMA26 {latest['EMA_Slow']:.2f}",
            "Signal": ema_sig,
            "Rule Logic": "Shorter EMA above longer EMA indicates positive momentum.",
        }
    )

    # 3. RSI
    rsi_val = float(latest["RSI"])
    if rsi_val < 30:
        rsi_sig = "BUY"
    elif rsi_val > 70:
        rsi_sig = "SELL"
    else:
        rsi_sig = "HOLD"
    rows.append(
        {
            "Indicator": "RSI (14)",
            "Current Reading": f"{rsi_val:.1f}",
            "Signal": rsi_sig,
            "Rule Logic": "RSI below 30 indicates oversold rebound zone; RSI above 70 indicates overbought risk.",
        }
    )

    # 4. MACD
    macd_bull = (latest["MACD"] > latest["MACD_Signal"]) and (latest["MACD_Hist"] >= prev["MACD_Hist"])
    macd_bear = (latest["MACD"] < latest["MACD_Signal"]) and (latest["MACD_Hist"] <= prev["MACD_Hist"])
    macd_sig = "BUY" if macd_bull else "SELL" if macd_bear else "HOLD"
    rows.append(
        {
            "Indicator": "MACD",
            "Current Reading": f"MACD {latest['MACD']:.2f} | Sig {latest['MACD_Signal']:.2f}",
            "Signal": macd_sig,
            "Rule Logic": "MACD above signal line with expanding histogram supports bullish momentum.",
        }
    )

    # 5. Bollinger Bands
    if latest["Close"] <= latest["BB_Lower"] * 1.01:
        bb_sig = "BUY"
    elif latest["Close"] >= latest["BB_Upper"] * 0.99:
        bb_sig = "SELL"
    else:
        bb_sig = "HOLD"
    rows.append(
        {
            "Indicator": "Bollinger Bands",
            "Current Reading": f"Low {latest['BB_Lower']:.2f} | Mid {latest['BB_Mid']:.2f} | Up {latest['BB_Upper']:.2f}",
            "Signal": bb_sig,
            "Rule Logic": "Price near lower band suggests mean-reversion bounce; near upper band suggests stretch.",
        }
    )

    # 6. Stochastic Oscillator
    sk = float(latest["Stoch_K"])
    sd = float(latest["Stoch_D"])
    if sk < 20 and sk > sd:
        stoch_sig = "BUY"
    elif sk > 80 and sk < sd:
        stoch_sig = "SELL"
    else:
        stoch_sig = "HOLD"
    rows.append(
        {
            "Indicator": "Stochastic (%K/%D)",
            "Current Reading": f"%K {sk:.1f} / %D {sd:.1f}",
            "Signal": stoch_sig,
            "Rule Logic": "Oversold bullish cross below 20 favors BUY; overbought bearish cross above 80 favors SELL.",
        }
    )

    # 7. VWAP
    vwap_sig = "BUY" if latest["Close"] > latest["VWAP"] else "SELL"
    rows.append(
        {
            "Indicator": "VWAP",
            "Current Reading": f"Close {latest['Close']:.2f} vs VWAP {latest['VWAP']:.2f}",
            "Signal": vwap_sig,
            "Rule Logic": "Trading above VWAP reflects buyer control; below VWAP reflects seller pressure.",
        }
    )

    # 8. ADX Trend Strength
    adx_val = float(latest["ADX"])
    if adx_val >= 25 and latest["Plus_DI"] > latest["Minus_DI"]:
        adx_sig = "BUY"
    elif adx_val >= 25 and latest["Minus_DI"] > latest["Plus_DI"]:
        adx_sig = "SELL"
    else:
        adx_sig = "HOLD"
    rows.append(
        {
            "Indicator": "ADX Trend Strength",
            "Current Reading": f"ADX {adx_val:.1f} (+DI {latest['Plus_DI']:.1f} / -DI {latest['Minus_DI']:.1f})",
            "Signal": adx_sig,
            "Rule Logic": "ADX of 25 or higher confirms directional trend strength; lower values indicate range/chop.",
        }
    )

    return pd.DataFrame(rows)


# ==============================================================================
# 5. STRATEGY ENGINE & AI SIGNAL EXPLANATION
# ==============================================================================
STRATEGY_TYPES = [
    "Moving Average Crossover",
    "RSI Mean Reversion",
    "MACD Momentum",
    "Bollinger Bands Reversion",
    "Momentum Breakout",
    "Mean Reversion Z-Score",
    "Trend Following (EMA + ADX)",
]


def compute_strategy_raw_position(ind_df: pd.DataFrame, strategy_name: str, params: dict) -> pd.Series:
    """
    Compute raw target directional position (-1 short, 0 flat, +1 long) at each bar
    from indicator values. Note: Backtester shifts this by 1 bar to prevent look-ahead bias.
    """
    close = ind_df["Close"]
    idx = ind_df.index

    if strategy_name == "Moving Average Crossover":
        fast_w = int(params.get("fast_window", 20))
        slow_w = int(params.get("slow_window", 50))
        f_ma = close.rolling(fast_w, min_periods=1).mean()
        s_ma = close.rolling(slow_w, min_periods=1).mean()
        pos = pd.Series(np.where(f_ma > s_ma, 1.0, 0.0), index=idx)

    elif strategy_name == "RSI Mean Reversion":
        period = int(params.get("rsi_period", 14))
        oversold = float(params.get("rsi_oversold", 30.0))
        overbought = float(params.get("rsi_overbought", 70.0))
        allow_short = bool(params.get("allow_short", False))

        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        rsi = (100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))).fillna(50.0)

        state = np.zeros(len(ind_df))
        curr = 0.0
        for i, r in enumerate(rsi.values):
            if r <= oversold:
                curr = 1.0
            elif r >= overbought:
                curr = -1.0 if allow_short else 0.0
            state[i] = curr
        pos = pd.Series(state, index=idx)

    elif strategy_name == "MACD Momentum":
        macd = ind_df["MACD"]
        sig = ind_df["MACD_Signal"]
        allow_short = bool(params.get("allow_short", False))
        pos = pd.Series(
            np.where(macd > sig, 1.0, np.where(allow_short, -1.0, 0.0)),
            index=idx,
        )

    elif strategy_name == "Bollinger Bands Reversion":
        period = int(params.get("bb_period", 20))
        num_std = float(params.get("bb_std", 2.0))
        allow_short = bool(params.get("allow_short", False))
        mid = close.rolling(period, min_periods=1).mean()
        std = close.rolling(period, min_periods=1).std().fillna(0.0)
        lower = mid - num_std * std
        upper = mid + num_std * std

        state = np.zeros(len(ind_df))
        curr = 0.0
        for i in range(len(ind_df)):
            if close.iloc[i] <= lower.iloc[i]:
                curr = 1.0
            elif close.iloc[i] >= upper.iloc[i]:
                curr = -1.0 if allow_short else 0.0
            elif abs(close.iloc[i] - mid.iloc[i]) / max(mid.iloc[i], 1e-6) < 0.003:
                curr = 0.0
            state[i] = curr
        pos = pd.Series(state, index=idx)

    elif strategy_name == "Momentum Breakout":
        lookback = int(params.get("mom_lookback", 20))
        threshold = float(params.get("mom_threshold", 0.03))
        mom = close.pct_change(lookback).fillna(0.0)
        allow_short = bool(params.get("allow_short", False))
        pos = pd.Series(
            np.where(mom > threshold, 1.0, np.where((mom < -threshold) & allow_short, -1.0, 0.0)),
            index=idx,
        )

    elif strategy_name == "Mean Reversion Z-Score":
        lookback = int(params.get("z_lookback", 20))
        entry_z = float(params.get("z_entry", 1.5))
        allow_short = bool(params.get("allow_short", False))
        mean_p = close.rolling(lookback, min_periods=1).mean()
        std_p = close.rolling(lookback, min_periods=1).std().replace(0.0, np.nan)
        z_score = ((close - mean_p) / std_p).fillna(0.0)

        state = np.zeros(len(ind_df))
        curr = 0.0
        for i, z in enumerate(z_score.values):
            if z <= -entry_z:
                curr = 1.0
            elif z >= entry_z:
                curr = -1.0 if allow_short else 0.0
            elif abs(z) < 0.25:
                curr = 0.0
            state[i] = curr
        pos = pd.Series(state, index=idx)

    else:  # "Trend Following (EMA + ADX)"
        adx_min = float(params.get("adx_min", 22.0))
        bull_cond = (ind_df["EMA_Fast"] > ind_df["EMA_Slow"]) & (ind_df["ADX"] >= adx_min)
        bear_cond = (ind_df["EMA_Fast"] < ind_df["EMA_Slow"]) & (ind_df["ADX"] >= adx_min)
        allow_short = bool(params.get("allow_short", False))
        pos = pd.Series(
            np.where(bull_cond, 1.0, np.where(bear_cond & allow_short, -1.0, 0.0)),
            index=idx,
        )

    return pos.fillna(0.0)


def synthesize_ai_signal_report(ticker: str, ind_df: pd.DataFrame, strategy_name: str, params: dict) -> dict:
    """Generate composite AI research signal (BUY / SELL / HOLD), confidence score, and rationale."""
    raw_pos = compute_strategy_raw_position(ind_df, strategy_name, params)
    strat_curr = float(raw_pos.iloc[-1])

    latest = ind_df.iloc[-1]
    score = 0.0
    reasons: List[str] = []

    # Trend score
    if latest["EMA_Fast"] > latest["EMA_Slow"]:
        score += 0.30
        reasons.append(f"EMA({int(params.get('ema_fast', 12))}) sits above EMA({int(params.get('ema_slow', 26))}), confirming upward trend bias.")
    else:
        score -= 0.30
        reasons.append("Shorter EMA is below longer EMA, indicating downward or corrective trend pressure.")

    # Momentum / RSI score
    rsi_val = float(latest["RSI"])
    if rsi_val < 32:
        score += 0.25
        reasons.append(f"RSI at {rsi_val:.1f} signals oversold conditions with potential mean-reversion bounce.")
    elif rsi_val > 68:
        score -= 0.25
        reasons.append(f"RSI at {rsi_val:.1f} signals overbought conditions where upside momentum may cool.")
    else:
        reasons.append(f"RSI at {rsi_val:.1f} is in a neutral zone.")

    # MACD score
    if latest["MACD"] > latest["MACD_Signal"]:
        score += 0.20
        reasons.append("MACD line is above its signal line, supporting positive momentum.")
    else:
        score -= 0.20
        reasons.append("MACD line is below its signal line, reflecting softer momentum.")

    # VWAP & ADX regime
    if latest["Close"] >= latest["VWAP"]:
        score += 0.15
        reasons.append(f"Price ({latest['Close']:.2f}) trades above VWAP ({latest['VWAP']:.2f}).")
    else:
        score -= 0.15
        reasons.append(f"Price ({latest['Close']:.2f}) trades below VWAP ({latest['VWAP']:.2f}).")

    # Blend selected strategy posture
    score = max(-1.0, min(1.0, score + 0.20 * strat_curr))

    if score >= 0.22:
        action = "BUY"
    elif score <= -0.22:
        action = "SELL"
    else:
        action = "HOLD"

    confidence = min(95.0, max(51.0, 52.0 + abs(score) * 42.0))
    adx_val = float(latest["ADX"])
    regime = "Strong Trend" if adx_val >= 25 else "Range / Mean-Reverting"

    summary = (
        f"For {ticker}, the multi-factor research engine evaluates {strategy_name} inside a '{regime}' regime "
        f"(ADX {adx_val:.1f}). Composite score of {score:+.2f} yields a {action} research signal at {confidence:.1f}% model confidence."
    )

    return {
        "action": action,
        "confidence": confidence,
        "score": score,
        "regime": regime,
        "summary": summary,
        "reasons": reasons,
    }


# ==============================================================================
# 6. QUANTITATIVE BACKTESTING ENGINE (NO LOOK-AHEAD BIAS)
# ==============================================================================
def run_backtest(
    df: pd.DataFrame,
    strategy_name: str,
    params: dict,
    initial_capital: float = 100000.0,
    position_size_pct: float = 1.0,
    commission_bps: float = 10.0,
    slippage_bps: float = 5.0,
    stop_loss_pct: Optional[float] = 0.08,
    take_profit_pct: Optional[float] = 0.18,
    risk_free_rate: float = 0.04,
) -> dict:
    """
    Execute a bar-by-bar backtest with strict 1-bar signal lag (no look-ahead bias),
    transaction costs, slippage, position sizing, and stop-loss / take-profit rules.
    """
    ind_df = compute_indicators(df)
    raw_signals = compute_strategy_raw_position(ind_df, strategy_name, params)

    # Shift raw signals by 1 bar so decisions made on close t execute from t to t+1
    exec_signals = raw_signals.shift(1).fillna(0.0)

    closes = ind_df["Close"].values
    highs = ind_df["High"].values
    lows = ind_df["Low"].values
    dates = ind_df.index

    cost_rate = (commission_bps + slippage_bps) / 10000.0
    pos_frac = max(0.05, min(1.0, float(position_size_pct)))

    equity = float(initial_capital)
    cash = float(initial_capital)
    shares = 0.0
    entry_price: Optional[float] = None
    entry_date: Optional[pd.Timestamp] = None
    active_dir = 0.0  # +1 long, -1 short, 0 flat

    equity_curve = [equity]
    trades: List[dict] = []

    for i in range(1, len(ind_df)):
        price = float(closes[i])
        prev_price = float(closes[i - 1])
        dt = dates[i]
        target_dir = float(exec_signals.iloc[i])

        # Mark-to-market before checking exits/rebalances
        if active_dir > 0 and shares > 0:
            mtm_equity = cash + shares * price
        elif active_dir < 0 and shares > 0:
            # Short P&L approximation: entry_notional + (entry_price - price) * shares
            mtm_equity = cash + (entry_price - price) * shares
        else:
            mtm_equity = cash

        # Check Stop-Loss / Take-Profit on active position
        exit_reason: Optional[str] = None
        if active_dir > 0 and entry_price and entry_price > 0:
            pnl_pct = (price - entry_price) / entry_price
            if stop_loss_pct is not None and stop_loss_pct > 0 and pnl_pct <= -stop_loss_pct:
                exit_reason = "Stop-Loss"
            elif take_profit_pct is not None and take_profit_pct > 0 and pnl_pct >= take_profit_pct:
                exit_reason = "Take-Profit"
        elif active_dir < 0 and entry_price and entry_price > 0:
            pnl_pct = (entry_price - price) / entry_price
            if stop_loss_pct is not None and stop_loss_pct > 0 and pnl_pct <= -stop_loss_pct:
                exit_reason = "Stop-Loss"
            elif take_profit_pct is not None and take_profit_pct > 0 and pnl_pct >= take_profit_pct:
                exit_reason = "Take-Profit"

        if exit_reason is not None:
            target_dir = 0.0

        # Close existing trade if direction changes or exits to flat
        if active_dir != 0.0 and target_dir != active_dir:
            if active_dir > 0 and shares > 0:
                gross_proceeds = shares * price
                fee = gross_proceeds * cost_rate
                cash += gross_proceeds - fee
                realized_pnl = (price - entry_price) * shares - fee
                ret_pct = ((price - entry_price) / entry_price) * 100.0 if entry_price else 0.0
                trades.append(
                    {
                        "Entry Date": entry_date.strftime("%Y-%m-%d") if entry_date else "",
                        "Exit Date": dt.strftime("%Y-%m-%d"),
                        "Side": "LONG",
                        "Shares": round(shares, 4),
                        "Entry Price": round(entry_price, 2),
                        "Exit Price": round(price, 2),
                        "Fee ($)": round(fee, 2),
                        "PnL ($)": round(realized_pnl, 2),
                        "Return (%)": round(ret_pct, 2),
                        "Reason": exit_reason or "Signal Exit",
                    }
                )
            elif active_dir < 0 and shares > 0:
                notional = shares * entry_price
                gross_pnl = (entry_price - price) * shares
                fee = (shares * price) * cost_rate
                cash += notional + gross_pnl - fee
                realized_pnl = gross_pnl - fee
                ret_pct = ((entry_price - price) / entry_price) * 100.0 if entry_price else 0.0
                trades.append(
                    {
                        "Entry Date": entry_date.strftime("%Y-%m-%d") if entry_date else "",
                        "Exit Date": dt.strftime("%Y-%m-%d"),
                        "Side": "SHORT",
                        "Shares": round(shares, 4),
                        "Entry Price": round(entry_price, 2),
                        "Exit Price": round(price, 2),
                        "Fee ($)": round(fee, 2),
                        "PnL ($)": round(realized_pnl, 2),
                        "Return (%)": round(ret_pct, 2),
                        "Reason": exit_reason or "Signal Exit",
                    }
                )

            shares = 0.0
            entry_price = None
            entry_date = None
            active_dir = 0.0

        # Open new position if target_dir != 0 and currently flat
        if active_dir == 0.0 and target_dir != 0.0 and exit_reason is None:
            alloc_capital = cash * pos_frac
            if alloc_capital > 1.0 and price > 0:
                qty = alloc_capital / price
                fee = alloc_capital * cost_rate
                if cash >= alloc_capital + fee * 0.1:
                    cash -= alloc_capital + fee
                    shares = qty
                    entry_price = price
                    entry_date = dt
                    active_dir = 1.0 if target_dir > 0 else -1.0

        # End-of-bar equity
        if active_dir > 0 and shares > 0:
            equity = cash + shares * price
        elif active_dir < 0 and shares > 0:
            equity = cash + (shares * entry_price) + (entry_price - price) * shares
        else:
            equity = cash
        equity_curve.append(max(0.0, equity))

    eq_series = pd.Series(equity_curve, index=dates, name="Strategy_Equity")
    strat_rets = eq_series.pct_change().fillna(0.0)
    bench_curve = (closes / closes[0]) * initial_capital
    bench_series = pd.Series(bench_curve, index=dates, name="Buy_and_Hold")

    # Performance metrics
    total_return = (eq_series.iloc[-1] / initial_capital) - 1.0
    n_years = max((dates[-1] - dates[0]).days / 365.25, 1.0 / 252.0)
    cagr = ((eq_series.iloc[-1] / max(initial_capital, 1e-6)) ** (1.0 / n_years)) - 1.0

    ann_vol = float(strat_rets.std() * math.sqrt(252.0))
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    excess_rets = strat_rets - daily_rf

    sharpe = (
        float((excess_rets.mean() / excess_rets.std()) * math.sqrt(252.0))
        if excess_rets.std() > 1e-12
        else 0.0
    )

    downside_rets = np.minimum(0.0, excess_rets.values)
    downside_dev = float(np.sqrt(np.mean(downside_rets**2)) * math.sqrt(252.0))
    sortino = float((cagr - risk_free_rate) / downside_dev) if downside_dev > 1e-12 else 0.0

    roll_max = eq_series.cummax()
    drawdown = (eq_series - roll_max) / roll_max.replace(0.0, np.nan)
    max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0
    calmar = float(cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-9 else 0.0

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        wins = trades_df[trades_df["PnL ($)"] > 0]["PnL ($)"]
        losses = trades_df[trades_df["PnL ($)"] < 0]["PnL ($)"]
        win_rate = float(len(wins) / len(trades_df))
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        gross_profit = float(wins.sum()) if len(wins) > 0 else 0.0
        gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else (99.9 if gross_profit > 0 else 0.0)
    else:
        win_rate = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        profit_factor = 0.0

    return {
        "strategy": strategy_name,
        "equity_curve": eq_series,
        "benchmark_curve": bench_series,
        "drawdown": drawdown.fillna(0.0),
        "returns": strat_rets,
        "trades_df": trades_df,
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "final_equity": float(eq_series.iloc[-1]),
    }


# ==============================================================================
# 7. PORTFOLIO OPTIMIZATION & RISK ANALYTICS
# ==============================================================================
def optimize_markowitz_portfolios(
    prices_df: pd.DataFrame,
    risk_free_rate: float = 0.04,
    num_portfolios: int = 1500,
) -> dict:
    """Compute Monte Carlo portfolios, Minimum-Variance portfolio, and Maximum-Sharpe portfolio."""
    returns = prices_df.pct_change().dropna()
    assets = list(returns.columns)
    n_assets = len(assets)
    mean_ret = returns.mean().values * 252.0
    cov_mat = returns.cov().values * 252.0 + np.eye(n_assets) * 1e-8

    def port_stats(w: np.ndarray) -> Tuple[float, float, float]:
        r = float(np.dot(w, mean_ret))
        v = float(math.sqrt(max(np.dot(w.T, np.dot(cov_mat, w)), 1e-12)))
        s = (r - risk_free_rate) / v if v > 1e-9 else 0.0
        return r, v, s

    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},)
    init_w = np.ones(n_assets) / n_assets

    # Minimum Variance
    min_var_res = minimize(
        lambda w: float(np.dot(w.T, np.dot(cov_mat, w))),
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    min_var_w = min_var_res.x if min_var_res.success else init_w
    mv_ret, mv_vol, mv_sharpe = port_stats(min_var_w)

    # Maximum Sharpe
    max_sr_res = minimize(
        lambda w: -port_stats(w)[2],
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    max_sr_w = max_sr_res.x if max_sr_res.success else init_w
    ms_ret, ms_vol, ms_sharpe = port_stats(max_sr_w)

    # Monte Carlo cloud for efficient frontier visualization
    rng = np.random.default_rng(42)
    mc_weights = rng.dirichlet(np.ones(n_assets), size=num_portfolios)
    mc_rets = mc_weights @ mean_ret
    mc_vols = np.sqrt(np.einsum("ij,jk,ik->i", mc_weights, cov_mat, mc_weights))
    mc_sharpes = (mc_rets - risk_free_rate) / np.maximum(mc_vols, 1e-9)

    # Efficient frontier curve across target returns
    target_grid = np.linspace(min(mv_ret, float(np.min(mean_ret))), max(ms_ret, float(np.max(mean_ret))), 35)
    frontier_vols = []
    frontier_rets = []
    for tr in target_grid:
        ef_cons = (
            {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},
            {"type": "eq", "fun": lambda w, target=tr: float(np.dot(w, mean_ret)) - target},
        )
        res = minimize(
            lambda w: float(np.dot(w.T, np.dot(cov_mat, w))),
            init_w,
            method="SLSQP",
            bounds=bounds,
            constraints=ef_cons,
        )
        if res.success:
            frontier_rets.append(float(tr))
            frontier_vols.append(float(math.sqrt(max(res.fun, 1e-12))))

    return {
        "assets": assets,
        "returns_df": returns,
        "corr_matrix": returns.corr(),
        "mc_rets": mc_rets,
        "mc_vols": mc_vols,
        "mc_sharpes": mc_sharpes,
        "frontier_rets": frontier_rets,
        "frontier_vols": frontier_vols,
        "min_var": {"weights": min_var_w, "return": mv_ret, "vol": mv_vol, "sharpe": mv_sharpe},
        "max_sharpe": {"weights": max_sr_w, "return": ms_ret, "vol": ms_vol, "sharpe": ms_sharpe},
    }


def compute_risk_analytics(asset_returns: pd.Series, bench_returns: pd.Series, confidence: float = 0.95) -> dict:
    """Compute Historical & Parametric VaR, CVaR, Beta, Alpha, and Drawdown series."""
    aligned = pd.concat([asset_returns, bench_returns], axis=1).dropna()
    aligned.columns = ["asset", "bench"]
    r = aligned["asset"]
    b = aligned["bench"]

    alpha_tail = 1.0 - confidence
    hist_var = float(np.percentile(r, alpha_tail * 100.0))
    tail_losses = r[r <= hist_var]
    hist_cvar = float(tail_losses.mean()) if len(tail_losses) > 0 else hist_var

    # Parametric normal VaR
    mu = float(r.mean())
    sigma = float(r.std())
    z_map = {0.90: 1.2816, 0.95: 1.6449, 0.99: 2.3263}
    z_val = z_map.get(round(confidence, 2), 1.6449)
    param_var = float(-(mu - z_val * sigma)) * -1.0

    # Beta & Alpha via OLS regression
    if len(aligned) > 10 and b.var() > 1e-12:
        X = sm.add_constant(b.values)
        model = sm.OLS(r.values, X).fit()
        daily_alpha = float(model.params[0])
        beta = float(model.params[1])
        ann_alpha = daily_alpha * 252.0
        r_squared = float(model.rsquared)
    else:
        beta = 1.0
        ann_alpha = 0.0
        r_squared = 0.0

    wealth = (1.0 + r).cumprod()
    dd = (wealth - wealth.cummax()) / wealth.cummax()

    return {
        "hist_var_daily": hist_var,
        "hist_cvar_daily": hist_cvar,
        "param_var_daily": param_var,
        "beta": beta,
        "ann_alpha": ann_alpha,
        "r_squared": r_squared,
        "ann_vol": sigma * math.sqrt(252.0),
        "drawdown": dd,
        "max_drawdown": float(dd.min()) if not dd.empty else 0.0,
    }


# ==============================================================================
# 8. AI PREDICTIVE ANALYTICS (CHRONOLOGICAL TRAIN/TEST SPLIT)
# ==============================================================================
def build_ml_features(ind_df: pd.DataFrame) -> pd.DataFrame:
    """Create non-leaky lagged features for price trend, return, volatility, and regime modeling."""
    feat = pd.DataFrame(index=ind_df.index)
    ret = ind_df["Close"].pct_change().fillna(0.0)

    for lag in [1, 2, 3, 5, 10]:
        feat[f"ret_lag_{lag}"] = ret.shift(lag)
    feat["vol_10"] = ret.rolling(10).std()
    feat["vol_20"] = ret.rolling(20).std()
    feat["rsi"] = ind_df["RSI"]
    feat["macd_hist"] = ind_df["MACD_Hist"]
    feat["adx"] = ind_df["ADX"]
    feat["sma_ratio"] = ind_df["SMA_Fast"] / ind_df["SMA_Slow"].replace(0.0, np.nan)
    feat["bb_pos"] = (ind_df["Close"] - ind_df["BB_Lower"]) / (
        (ind_df["BB_Upper"] - ind_df["BB_Lower"]).replace(0.0, np.nan)
    )

    # Targets (next-bar return, next-bar direction, next-5d realized vol)
    feat["target_next_ret"] = ret.shift(-1)
    feat["target_trend_up"] = (ret.shift(-1) > 0).astype(int)
    feat["target_next_vol"] = ret.shift(-1).rolling(5).std().shift(-4)

    # Market regime classification (0: Low-Vol Bull, 1: High-Vol / Bear, 2: Range / Transition)
    rolling_20_ret = ret.rolling(20).mean() * 252.0
    rolling_20_vol = ret.rolling(20).std() * math.sqrt(252.0)
    vol_med = rolling_20_vol.median()
    regime = np.where(
        (rolling_20_ret > 0.05) & (rolling_20_vol <= vol_med * 1.15),
        0,
        np.where(rolling_20_vol > vol_med * 1.15, 1, 2),
    )
    feat["regime"] = regime
    return feat


def run_predictive_models(ind_df: pd.DataFrame, model_choice: str, test_ratio: float = 0.25) -> dict:
    """
    Train and evaluate Linear Regression, Random Forest, XGBoost, and Neural Sequence (LSTM-style MLP)
    using a strict chronological train/test split to prevent data leakage.
    """
    feat_df = build_ml_features(ind_df)
    feature_cols = [c for c in feat_df.columns if not c.startswith("target_") and c != "regime"]

    clean = feat_df.dropna(subset=feature_cols + ["target_next_ret", "target_trend_up", "target_next_vol"])
    if len(clean) < 60:
        return {"error": "Insufficient clean observations after indicator warmup for chronological modeling."}

    split_idx = int(len(clean) * (1.0 - test_ratio))
    split_idx = max(30, min(len(clean) - 10, split_idx))

    train_df = clean.iloc[:split_idx]
    test_df = clean.iloc[split_idx:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    X_test = scaler.transform(test_df[feature_cols].values)

    y_ret_train = train_df["target_next_ret"].values
    y_ret_test = test_df["target_next_ret"].values

    y_cls_train = train_df["target_trend_up"].values
    y_cls_test = test_df["target_trend_up"].values

    y_vol_train = train_df["target_next_vol"].values
    y_vol_test = test_df["target_next_vol"].values

    if model_choice == "Linear Regression":
        reg_model = Ridge(alpha=1.0)
        cls_model = LogisticRegression(max_iter=500)
        vol_model = Ridge(alpha=1.0)
    elif model_choice == "Random Forest":
        reg_model = RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42, n_jobs=-1)
        cls_model = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42, n_jobs=-1)
        vol_model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
    elif model_choice == "XGBoost":
        reg_model = XGBRegressor(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=0,
        )
        cls_model = XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
        vol_model = XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            verbosity=0,
        )
    else:  # "Neural Sequence (LSTM-Style MLP)"
        reg_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42)
        cls_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42)
        vol_model = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=350, random_state=42)

    reg_model.fit(X_train, y_ret_train)
    cls_model.fit(X_train, y_cls_train)
    vol_model.fit(X_train, y_vol_train)

    pred_ret_test = reg_model.predict(X_test)
    pred_cls_test = cls_model.predict(X_test)
    pred_vol_test = np.maximum(0.0005, vol_model.predict(X_test))

    # Reconstruct predicted price trajectory on test set from actual prior close
    actual_close_test = ind_df.loc[test_df.index, "Close"]
    prev_actual_close = ind_df["Close"].shift(1).loc[test_df.index].fillna(actual_close_test.iloc[0])
    pred_close_test = pd.Series(prev_actual_close.values * (1.0 + pred_ret_test), index=test_df.index)

    # Generate a 10-day forward forecast cone from latest feature row
    latest_feat_row = feat_df[feature_cols].ffill().iloc[[-1]]
    X_latest = scaler.transform(latest_feat_row.values)
    next_ret_est = float(reg_model.predict(X_latest)[0])
    next_vol_est = float(np.clip(vol_model.predict(X_latest)[0], 0.005, 0.06))
    next_up_prob = (
        float(cls_model.predict_proba(X_latest)[0][1])
        if hasattr(cls_model, "predict_proba")
        else float(cls_model.predict(X_latest)[0])
    )

    last_date = ind_df.index[-1]
    last_close = float(ind_df["Close"].iloc[-1])
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=10)
    damped_ret = np.clip(next_ret_est, -0.015, 0.015) * (0.85 ** np.arange(10))
    forecast_prices = last_close * np.cumprod(1.0 + damped_ret)
    upper_cone = forecast_prices * (1.0 + 1.5 * next_vol_est * np.sqrt(np.arange(1, 11)))
    lower_cone = forecast_prices * np.maximum(0.5, 1.0 - 1.5 * next_vol_est * np.sqrt(np.arange(1, 11)))

    regime_labels = {0: "Bull / Low-Vol Expansion", 1: "High-Vol / Stress Regime", 2: "Consolidation / Range"}
    current_regime = regime_labels.get(int(feat_df["regime"].iloc[-1]), "Consolidation / Range")

    return {
        "model_name": model_choice,
        "rmse": float(math.sqrt(mean_squared_error(y_ret_test, pred_ret_test))),
        "mae": float(mean_absolute_error(y_ret_test, pred_ret_test)),
        "r2": float(r2_score(y_ret_test, pred_ret_test)),
        "acc": float(accuracy_score(y_cls_test, pred_cls_test)),
        "f1": float(f1_score(y_cls_test, pred_cls_test, zero_division=0)),
        "vol_rmse": float(math.sqrt(mean_squared_error(y_vol_test, pred_vol_test))),
        "actual_close_test": actual_close_test,
        "pred_close_test": pred_close_test,
        "pred_vol_test": pd.Series(pred_vol_test * math.sqrt(252.0), index=test_df.index),
        "actual_vol_test": pd.Series(y_vol_test * math.sqrt(252.0), index=test_df.index),
        "future_dates": future_dates,
        "forecast_prices": forecast_prices,
        "upper_cone": upper_cone,
        "lower_cone": lower_cone,
        "next_up_prob": next_up_prob,
        "next_ann_vol_pct": next_vol_est * math.sqrt(252.0) * 100.0,
        "current_regime": current_regime,
        "regime_series": feat_df["regime"].map(regime_labels),
    }


# ==============================================================================
# 9. SIDEBAR NAVIGATION & GLOBAL CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("### ⚡ ApexQuant Terminal")
    st.caption("Institutional Quant Research Suite")

    selected_page = st.radio("Navigation", NAV_SECTIONS, index=NAV_SECTIONS.index(st.session_state.nav_page))
    st.session_state.nav_page = selected_page

    st.markdown("---")
    ticker_input = st.text_input("Active Ticker Symbol", value=st.session_state.selected_ticker).strip().upper()
    if ticker_input:
        st.session_state.selected_ticker = ticker_input

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        lookback_days = st.selectbox("History Window", [180, 365, 730, 1095], index=1, format_func=lambda d: f"{d}D")
    with col_sb2:
        bench_choice = st.selectbox("Benchmark", list(BENCHMARK_TICKERS.keys()), index=0)
        st.session_state.selected_benchmark = bench_choice

    st.markdown("**Watchlist**")
    wl_pick = st.selectbox("Quick Load Watchlist", st.session_state.watchlist)
    if st.button("Load Watchlist Ticker", use_container_width=True):
        st.session_state.selected_ticker = wl_pick
        st.rerun()

    st.markdown("---")
    st.caption(f"Mode: {'Demo Fallback' if st.session_state.demo_mode else 'Live + Fallback'} | {st.session_state.theme_mode}")

inject_custom_css(st.session_state.theme_mode)

end_dt = pd.Timestamp.today().normalize()
start_dt = end_dt - pd.Timedelta(days=int(lookback_days))
start_str = start_dt.strftime("%Y-%m-%d")
end_str = end_dt.strftime("%Y-%m-%d")

active_ticker = st.session_state.selected_ticker
bench_ticker = BENCHMARK_TICKERS[st.session_state.selected_benchmark]

with st.spinner(f"Loading market intelligence for {active_ticker}..."):
    main_df_raw, data_source = fetch_ohlcv_data(active_ticker, start_str, end_str, force_demo=st.session_state.demo_mode)
    bench_df_raw, _ = fetch_ohlcv_data(bench_ticker, start_str, end_str, force_demo=st.session_state.demo_mode)

main_df = enrich_market_metrics(main_df_raw)
ind_df = compute_indicators(main_df)
plotly_tpl = get_plotly_template()


# ==============================================================================
# 10. APPLICATION MODULES (ALL 12 NAVIGATION SECTIONS)
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. MARKET OVERVIEW
# ------------------------------------------------------------------------------
if selected_page == "1. Market Overview":
    render_hero(
        "Global Market Intelligence & Benchmark Command",
        f"Data Feed: {data_source} | Active Focus: {active_ticker} vs. {st.session_state.selected_benchmark}",
        "LIVE MARKET OVERVIEW",
    )

    # Benchmark indices strip
    bench_cols = st.columns(len(BENCHMARK_TICKERS))
    for idx, (b_name, b_sym) in enumerate(BENCHMARK_TICKERS.items()):
        b_df, _ = fetch_ohlcv_data(b_sym, start_str, end_str, force_demo=st.session_state.demo_mode)
        b_df = enrich_market_metrics(b_df)
        last_val = float(b_df["Close"].iloc[-1])
        day_chg = float(b_df["Return"].iloc[-1]) * 100.0
        with bench_cols[idx]:
            render_kpi_card(
                b_name,
                f"{last_val:,.2f}",
                f"{day_chg:+.2f}% (1D)",
                sentiment="pos" if day_chg >= 0 else "neg",
            )

    # Watchlist management + live snapshot
    with st.expander("Manage Watchlist & Search Tickers", expanded=False):
        c_add, c_rem = st.columns([2, 1])
        with c_add:
            new_sym = st.text_input("Add Ticker to Watchlist", placeholder="e.g. AMD, MSFT, SPY").strip().upper()
            if st.button("Add Symbol") and new_sym and new_sym not in st.session_state.watchlist:
                st.session_state.watchlist.append(new_sym)
                st.rerun()
        with c_rem:
            rem_sym = st.selectbox("Remove Symbol", st.session_state.watchlist)
            if st.button("Remove Selected") and len(st.session_state.watchlist) > 1:
                st.session_state.watchlist.remove(rem_sym)
                st.rerun()

    st.subheader("Watchlist Performance Matrix")
    wl_rows = []
    for sym in st.session_state.watchlist:
        w_df, _ = fetch_ohlcv_data(sym, start_str, end_str, force_demo=st.session_state.demo_mode)
        w_df = enrich_market_metrics(w_df)
        latest_c = float(w_df["Close"].iloc[-1])
        d1 = float(w_df["Return"].iloc[-1]) * 100.0
        cum = float(w_df["Cum_Return"].iloc[-1]) * 100.0
        vol20 = float(w_df["Volatility_20D"].iloc[-1] or 0.0) * 100.0
        wl_rows.append(
            {
                "Ticker": sym,
                "Last Close ($)": round(latest_c, 2),
                "1D Return (%)": round(d1, 2),
                "Period Return (%)": round(cum, 2),
                "Ann. Vol 20D (%)": round(vol20, 2),
                "Volume": int(w_df["Volume"].iloc[-1]),
            }
        )
    st.dataframe(pd.DataFrame(wl_rows), use_container_width=True, hide_index=True)

    # Normalized Benchmark Comparison Chart
    st.subheader(f"Normalized Performance: {active_ticker} vs. Major Benchmarks")
    comp_tickers = tuple([active_ticker] + list(BENCHMARK_TICKERS.values()))
    multi_prices, _ = fetch_multi_asset_closes(comp_tickers, start_str, end_str, force_demo=st.session_state.demo_mode)
    if not multi_prices.empty:
        norm_prices = (multi_prices / multi_prices.iloc[0]) * 100.0
        fig_bench = go.Figure()
        label_map = {v: k for k, v in BENCHMARK_TICKERS.items()}
        label_map[active_ticker] = f"{active_ticker} (Selected)"
        palette = ["#00e5ff", "#10b981", "#8b5cf6", "#f59e0b"]
        for i, col in enumerate(norm_prices.columns):
            fig_bench.add_trace(
                go.Scatter(
                    x=norm_prices.index,
                    y=norm_prices[col],
                    mode="lines",
                    name=label_map.get(col, col),
                    line=dict(width=3 if col == active_ticker else 2, color=palette[i % len(palette)]),
                )
            )
        fig_bench.update_layout(
            template=plotly_tpl,
            height=420,
            yaxis_title="Indexed Performance (Base = 100)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_bench, use_container_width=True)

    render_disclaimer()


# ------------------------------------------------------------------------------
# 2. STOCK ANALYSIS
# ------------------------------------------------------------------------------
elif selected_page == "2. Stock Analysis":
    render_hero(
        f"{active_ticker} Deep-Dive Equity & Price Action Analysis",
        f"OHLCV Structure, Daily Return Distribution, Rolling Volatility & Volume | Source: {data_source}",
        "EQUITY ANALYTICS",
    )

    last_close = float(main_df["Close"].iloc[-1])
    prev_close = float(main_df["Close"].iloc[-2]) if len(main_df) > 1 else last_close
    pct_1d = ((last_close - prev_close) / max(prev_close, 1e-6)) * 100.0
    period_ret = float(main_df["Cum_Return"].iloc[-1]) * 100.0
    curr_vol = float(main_df["Volatility_20D"].iloc[-1] or 0.0) * 100.0
    avg_vol = float(main_df["Volume"].tail(20).mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Last Price", f"${last_close:,.2f}", f"{pct_1d:+.2f}% Today", "pos" if pct_1d >= 0 else "neg")
    with k2:
        render_kpi_card("Window Return", f"{period_ret:+.2f}%", f"{lookback_days}D Horizon", "pos" if period_ret >= 0 else "neg")
    with k3:
        render_kpi_card("20D Annualized Vol", f"{curr_vol:.2f}%", "Realized Volatility", "neu")
    with k4:
        render_kpi_card("Avg Volume (20D)", f"{avg_vol:,.0f}", f"Latest: {int(main_df['Volume'].iloc[-1]):,}", "neu")

    # Candlestick + Volume chart
    fig_candle = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
    )
    fig_candle.add_trace(
        go.Candlestick(
            x=main_df.index,
            open=main_df["Open"],
            high=main_df["High"],
            low=main_df["Low"],
            close=main_df["Close"],
            name=active_ticker,
            increasing_line_color="#10b981",
            decreasing_line_color="#f43f5e",
        ),
        row=1,
        col=1,
    )
    vol_colors = [
        "#10b981" if c >= o else "#f43f5e"
        for c, o in zip(main_df["Close"], main_df["Open"])
    ]
    fig_candle.add_trace(
        go.Bar(x=main_df.index, y=main_df["Volume"], name="Volume", marker_color=vol_colors, opacity=0.75),
        row=2,
        col=1,
    )
    fig_candle.update_layout(
        template=plotly_tpl,
        height=540,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )
    fig_candle.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig_candle.update_yaxes(title_text="Shares", row=2, col=1)
    st.plotly_chart(fig_candle, use_container_width=True)

    # Daily returns & volatility subplots
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Daily Returns Histogram")
        fig_hist = go.Figure(
            go.Histogram(
                x=main_df["Return"] * 100.0,
                nbinsx=45,
                marker_color="#00e5ff",
                opacity=0.82,
                name="Daily Return (%)",
            )
        )
        fig_hist.update_layout(template=plotly_tpl, height=340, xaxis_title="Daily Return (%)", yaxis_title="Frequency")
        st.plotly_chart(fig_hist, use_container_width=True)

    with c_right:
        st.subheader("Rolling 20D Annualized Volatility")
        fig_vol = go.Figure(
            go.Scatter(
                x=main_df.index,
                y=main_df["Volatility_20D"] * 100.0,
                mode="lines",
                fill="tozeroy",
                line=dict(color="#8b5cf6", width=2.2),
                name="20D Vol (%)",
            )
        )
        fig_vol.update_layout(template=plotly_tpl, height=340, yaxis_title="Annualized Vol (%)")
        st.plotly_chart(fig_vol, use_container_width=True)

    st.subheader("Recent OHLCV Market Data")
    st.dataframe(main_df.tail(25).sort_index(ascending=False), use_container_width=True)
    render_disclaimer()


# ------------------------------------------------------------------------------
# 3. TECHNICAL INDICATORS
# ------------------------------------------------------------------------------
elif selected_page == "3. Technical Indicators":
    render_hero(
        f"Technical Indicator Suite & Price Levels — {active_ticker}",
        "SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, VWAP, ADX, Fibonacci & Support/Resistance",
        "TECHNICAL SUITE",
    )

    with st.expander("Customize Indicator Parameters", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            sma_f = st.number_input("SMA Fast", 5, 100, 20)
            sma_s = st.number_input("SMA Slow", 10, 250, 50)
        with p2:
            ema_f = st.number_input("EMA Fast", 3, 60, 12)
            ema_s = st.number_input("EMA Slow", 10, 120, 26)
        with p3:
            rsi_p = st.number_input("RSI Period", 5, 40, 14)
            bb_p = st.number_input("Bollinger Period", 10, 60, 20)
        with p4:
            bb_k = st.number_input("Bollinger Std Dev", 1.0, 4.0, 2.0, step=0.25)
            adx_p = st.number_input("ADX Period", 5, 40, 14)

    ind_custom = compute_indicators(
        main_df,
        sma_fast=int(sma_f),
        sma_slow=int(sma_s),
        ema_fast=int(ema_f),
        ema_slow=int(ema_s),
        rsi_period=int(rsi_p),
        bb_period=int(bb_p),
        bb_std=float(bb_k),
        adx_period=int(adx_p),
    )
    fib_levels = compute_fibonacci_levels(main_df)
    sr_levels = detect_support_resistance(main_df)

    # Multi-panel technical chart
    fig_tech = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.44, 0.18, 0.20, 0.18],
        subplot_titles=(
            f"{active_ticker} Price, Moving Averages, Bollinger Bands & VWAP",
            "RSI (14) & Stochastic (%K / %D)",
            "MACD & Histogram",
            "ADX Trend Strength & ATR",
        ),
    )

    fig_tech.add_trace(
        go.Candlestick(
            x=ind_custom.index,
            open=ind_custom["Open"],
            high=ind_custom["High"],
            low=ind_custom["Low"],
            close=ind_custom["Close"],
            name="Price",
        ),
        row=1,
        col=1,
    )
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["SMA_Fast"], name=f"SMA {sma_f}", line=dict(color="#00e5ff", width=1.6)), row=1, col=1)
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["SMA_Slow"], name=f"SMA {sma_s}", line=dict(color="#f59e0b", width=1.6)), row=1, col=1)
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["VWAP"], name="VWAP", line=dict(color="#ec4899", width=1.5, dash="dot")), row=1, col=1)
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["BB_Upper"], name="BB Upper", line=dict(color="rgba(139,92,246,0.55)", width=1, dash="dash")), row=1, col=1)
    fig_tech.add_trace(
        go.Scatter(
            x=ind_custom.index,
            y=ind_custom["BB_Lower"],
            name="BB Lower",
            line=dict(color="rgba(139,92,246,0.55)", width=1, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(139,92,246,0.08)",
        ),
        row=1,
        col=1,
    )

    # Row 2: RSI & Stochastic
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["RSI"], name="RSI", line=dict(color="#00e5ff", width=1.8)), row=2, col=1)
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["Stoch_K"], name="Stoch %K", line=dict(color="#10b981", width=1.3)), row=2, col=1)
    fig_tech.add_hline(y=70, line_dash="dash", line_color="#f43f5e", row=2, col=1)
    fig_tech.add_hline(y=30, line_dash="dash", line_color="#10b981", row=2, col=1)

    # Row 3: MACD
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["MACD"], name="MACD", line=dict(color="#00e5ff", width=1.8)), row=3, col=1)
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["MACD_Signal"], name="Signal", line=dict(color="#f59e0b", width=1.5)), row=3, col=1)
    fig_tech.add_trace(go.Bar(x=ind_custom.index, y=ind_custom["MACD_Hist"], name="Histogram", marker_color="#8b5cf6", opacity=0.65), row=3, col=1)

    # Row 4: ADX & ATR
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["ADX"], name="ADX", line=dict(color="#10b981", width=1.8)), row=4, col=1)
    fig_tech.add_trace(go.Scatter(x=ind_custom.index, y=ind_custom["ATR"], name="ATR ($)", line=dict(color="#f43f5e", width=1.5)), row=4, col=1)
    fig_tech.add_hline(y=25, line_dash="dot", line_color="#94a3b8", row=4, col=1)

    fig_tech.update_layout(template=plotly_tpl, height=820, xaxis_rangeslider_visible=False, hovermode="x unified")
    st.plotly_chart(fig_tech, use_container_width=True)

    # Fibonacci + Support & Resistance + Rule-Based Signals
    c_fib, c_sr = st.columns(2)
    with c_fib:
        st.subheader("Fibonacci Retracement Levels")
        fib_df = pd.DataFrame([{"Level": k, "Price ($)": round(v, 2)} for k, v in fib_levels.items()])
        st.dataframe(fib_df, use_container_width=True, hide_index=True)

    with c_sr:
        st.subheader("Support & Resistance Zones")
        st.markdown(f"**Support Levels:** {', '.join(f'${x:,.2f}' for x in sr_levels['supports'])}")
        st.markdown(f"**Resistance Levels:** {', '.join(f'${x:,.2f}' for x in sr_levels['resistances'])}")
        st.markdown(f"**Current ATR ({adx_p}D):** ${float(ind_custom['ATR'].iloc[-1]):.2f}")

    st.subheader("Rule-Based Indicator Signals")
    sig_df = generate_indicator_signal_table(ind_custom)
    st.dataframe(sig_df, use_container_width=True, hide_index=True)
    render_disclaimer()


# ------------------------------------------------------------------------------
# 4. AI TRADING SIGNALS
# ------------------------------------------------------------------------------
elif selected_page == "4. AI Trading Signals":
    render_hero(
        f"AI-Assisted Trading Signals & Rationale — {active_ticker}",
        "Multi-Factor Technical Synthesis, Regime Detection, Confidence Scoring & Research Explanations",
        "AI SIGNAL ENGINE",
    )

    strat_sel = st.selectbox("Reference Strategy Lens", STRATEGY_TYPES, index=0)
    ai_report = synthesize_ai_signal_report(active_ticker, ind_df, strat_sel, {})

    c1, c2, c3 = st.columns(3)
    with c1:
        badge_html = render_signal_badge(ai_report["action"])
        st.markdown(
            f"""
            <div class="aq-card">
                <div class="aq-kpi-label">Research Signal</div>
                <div style="margin:0.45rem 0;">{badge_html}</div>
                <div class="aq-delta-neu">Composite Score: {ai_report['score']:+.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        render_kpi_card("Model Confidence", f"{ai_report['confidence']:.1f}%", "Multi-Indicator Alignment", "pos")
        render_progress_bar(ai_report["confidence"], "Signal Conviction")
    with c3:
        render_kpi_card("Detected Market Regime", ai_report["regime"], f"ADX: {float(ind_df['ADX'].iloc[-1]):.1f}", "neu")

    st.subheader("AI Signal Explanation & Factor Breakdown")
    st.info(ai_report["summary"])
    for r_item in ai_report["reasons"]:
        st.markdown(f"* {r_item}")

    st.subheader("Underlying Indicator Signals")
    st.dataframe(generate_indicator_signal_table(ind_df), use_container_width=True, hide_index=True)
    render_disclaimer()


# ------------------------------------------------------------------------------
# 5. STRATEGY BUILDER
# ------------------------------------------------------------------------------
elif selected_page == "5. Strategy Builder":
    render_hero(
        f"Custom Quantitative Strategy Builder — {active_ticker}",
        "Configure Parameters, Inspect Entry/Exit Posture & Send Directly to Backtesting Lab",
        "STRATEGY STUDIO",
    )

    strat_name = st.selectbox("Select Strategy Archetype", STRATEGY_TYPES)
    params: dict = {}

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        if strat_name == "Moving Average Crossover":
            params["fast_window"] = st.slider("Fast MA Window", 5, 60, 20)
            params["slow_window"] = st.slider("Slow MA Window", 20, 200, 50)
        elif strat_name == "RSI Mean Reversion":
            params["rsi_period"] = st.slider("RSI Period", 5, 30, 14)
            params["rsi_oversold"] = st.slider("Oversold Threshold", 10, 45, 30)
            params["rsi_overbought"] = st.slider("Overbought Threshold", 55, 90, 70)
        elif strat_name == "Bollinger Bands Reversion":
            params["bb_period"] = st.slider("BB Window", 10, 50, 20)
            params["bb_std"] = st.slider("Std Dev Multiplier", 1.0, 3.5, 2.0, step=0.25)
        elif strat_name == "Momentum Breakout":
            params["mom_lookback"] = st.slider("Momentum Lookback (Days)", 5, 60, 20)
            params["mom_threshold"] = st.slider("Breakout Threshold (%)", 1.0, 15.0, 3.0, step=0.5) / 100.0
        elif strat_name == "Mean Reversion Z-Score":
            params["z_lookback"] = st.slider("Z-Score Lookback", 10, 60, 20)
            params["z_entry"] = st.slider("Entry Z-Score", 0.75, 3.0, 1.5, step=0.25)
        elif strat_name == "Trend Following (EMA + ADX)":
            params["adx_min"] = st.slider("Minimum ADX Threshold", 10.0, 45.0, 22.0, step=1.0)
        else:
            st.write("Uses MACD line vs. Signal line crossover.")

    with p_col2:
        params["allow_short"] = st.toggle("Allow Short Signals (-1)", value=False)
        sl_pct = st.slider("Stop-Loss (%)", 0.0, 25.0, 8.0, step=0.5) / 100.0
        tp_pct = st.slider("Take-Profit (%)", 0.0, 60.0, 18.0, step=1.0) / 100.0

    with p_col3:
        pos_size = st.slider("Position Allocation (%)", 10, 100, 100, step=5) / 100.0
        init_cap = st.number_input("Backtest Capital ($)", min_value=1000.0, value=100000.0, step=5000.0)

    raw_pos = compute_strategy_raw_position(ind_df, strat_name, params)
    latest_pos = float(raw_pos.iloc[-1])
    curr_sig_label = "BUY / LONG" if latest_pos > 0 else "SELL / SHORT" if latest_pos < 0 else "HOLD / FLAT"

    st.markdown(f"**Current Raw Strategy Posture:** {render_signal_badge(curr_sig_label)}", unsafe_allow_html=True)

    fig_pos = go.Figure()
    fig_pos.add_trace(go.Scatter(x=ind_df.index, y=ind_df["Close"], name="Close ($)", line=dict(color="#00e5ff", width=2)))
    fig_pos.add_trace(
        go.Scatter(
            x=raw_pos.index,
            y=raw_pos.values,
            name="Target Position (-1/0/+1)",
            yaxis="y2",
            line=dict(color="#10b981", width=1.8, shape="hv"),
        )
    )
    fig_pos.update_layout(
        template=plotly_tpl,
        height=400,
        yaxis=dict(title="Price ($)"),
        yaxis2=dict(title="Position", overlaying="y", side="right", range=[-1.5, 1.5]),
        hovermode="x unified",
    )
    st.plotly_chart(fig_pos, use_container_width=True)

    if st.button("Run & Save Backtest to Lab", type="primary"):
        res = run_backtest(
            main_df,
            strat_name,
            params,
            initial_capital=float(init_cap),
            position_size_pct=float(pos_size),
            commission_bps=float(st.session_state.default_fee_bps),
            slippage_bps=float(st.session_state.default_slippage_bps),
            stop_loss_pct=sl_pct if sl_pct > 0 else None,
            take_profit_pct=tp_pct if tp_pct > 0 else None,
            risk_free_rate=float(st.session_state.risk_free_rate),
        )
        key = f"{strat_name} ({active_ticker})"
        st.session_state.saved_backtests[key] = res
        st.success(f"Saved '{key}' backtest — Total Return: {res['total_return']*100:+.2f}%, Sharpe: {res['sharpe']:.2f}")

    render_disclaimer()


# ------------------------------------------------------------------------------
# 6. BACKTESTING LAB
# ------------------------------------------------------------------------------
elif selected_page == "6. Backtesting Lab":
    render_hero(
        f"Quantitative Backtesting Engine — {active_ticker}",
        "No Look-Ahead Bias (1-Bar Execution Lag), Transaction Costs, Slippage, Stops & Risk Metrics",
        "BACKTEST ENGINE",
    )

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        bt_strat = st.selectbox("Strategy", STRATEGY_TYPES, key="bt_strat_sel")
        bt_cap = st.number_input("Initial Capital ($)", 5000.0, 10_000_000.0, 100000.0, step=10000.0)
    with b2:
        bt_pos = st.slider("Position Sizing (%)", 10, 100, 100, step=5, key="bt_pos_sl") / 100.0
        bt_short = st.toggle("Allow Shorting", value=False, key="bt_short_tg")
    with b3:
        bt_fee = st.number_input("Commission (bps)", 0.0, 100.0, float(st.session_state.default_fee_bps), step=1.0)
        bt_slip = st.number_input("Slippage (bps)", 0.0, 100.0, float(st.session_state.default_slippage_bps), step=1.0)
    with b4:
        bt_sl = st.number_input("Stop-Loss (%)", 0.0, 50.0, 8.0, step=0.5) / 100.0
        bt_tp = st.number_input("Take-Profit (%)", 0.0, 100.0, 18.0, step=1.0) / 100.0

    bt_params = {"allow_short": bt_short}
    bt_res = run_backtest(
        main_df,
        bt_strat,
        bt_params,
        initial_capital=float(bt_cap),
        position_size_pct=float(bt_pos),
        commission_bps=float(bt_fee),
        slippage_bps=float(bt_slip),
        stop_loss_pct=bt_sl if bt_sl > 0 else None,
        take_profit_pct=bt_tp if bt_tp > 0 else None,
        risk_free_rate=float(st.session_state.risk_free_rate),
    )
    st.session_state.saved_backtests[f"{bt_strat} ({active_ticker})"] = bt_res

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Total Return", f"{bt_res['total_return']*100:+.2f}%", f"Final: ${bt_res['final_equity']:,.2f}", "pos" if bt_res["total_return"] >= 0 else "neg")
        render_kpi_card("Annualized (CAGR)", f"{bt_res['cagr']*100:+.2f}%", "Compound Annual Rate", "pos" if bt_res["cagr"] >= 0 else "neg")
    with m2:
        render_kpi_card("Sharpe Ratio", f"{bt_res['sharpe']:.2f}", f"Rf: {st.session_state.risk_free_rate*100:.1f}%", "pos" if bt_res["sharpe"] >= 1 else "neu")
        render_kpi_card("Sortino Ratio", f"{bt_res['sortino']:.2f}", "Downside Risk Adjusted", "pos" if bt_res["sortino"] >= 1 else "neu")
    with m3:
        render_kpi_card("Max Drawdown", f"{bt_res['max_drawdown']*100:.2f}%", "Peak-to-Trough", "neg")
        render_kpi_card("Calmar Ratio", f"{bt_res['calmar']:.2f}", "CAGR / |Max DD|", "pos" if bt_res["calmar"] >= 0.5 else "neu")
    with m4:
        render_kpi_card("Win Rate", f"{bt_res['win_rate']*100:.1f}%", f"Profit Factor: {bt_res['profit_factor']:.2f}", "pos" if bt_res["win_rate"] >= 0.5 else "neu")
        render_kpi_card("Avg Win / Avg Loss", f"${bt_res['avg_win']:,.0f} / ${bt_res['avg_loss']:,.0f}", f"Trades: {len(bt_res['trades_df'])}", "neu")

    fig_eq = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
    )
    fig_eq.add_trace(
        go.Scatter(
            x=bt_res["equity_curve"].index,
            y=bt_res["equity_curve"].values,
            name=f"{bt_strat} Equity",
            line=dict(color="#00e5ff", width=2.4),
        ),
        row=1,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=bt_res["benchmark_curve"].index,
            y=bt_res["benchmark_curve"].values,
            name="Buy & Hold",
            line=dict(color="#94a3b8", width=1.8, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=bt_res["drawdown"].index,
            y=bt_res["drawdown"].values * 100.0,
            name="Drawdown (%)",
            fill="tozeroy",
            line=dict(color="#f43f5e", width=1.6),
        ),
        row=2,
        col=1,
    )
    fig_eq.update_layout(template=plotly_tpl, height=540, hovermode="x unified")
    fig_eq.update_yaxes(title_text="Portfolio ($)", row=1, col=1)
    fig_eq.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    st.plotly_chart(fig_eq, use_container_width=True)

    st.subheader("Executed Trade Log")
    if not bt_res["trades_df"].empty:
        st.dataframe(bt_res["trades_df"], use_container_width=True, hide_index=True)
    else:
        st.info("No closed trades triggered under the current parameter configuration and date window.")

    render_disclaimer()


# ------------------------------------------------------------------------------
# 7. PORTFOLIO OPTIMIZATION
# ------------------------------------------------------------------------------
elif selected_page == "7. Portfolio Optimization":
    render_hero(
        "Modern Portfolio Theory & Markowitz Optimization",
        "Minimum-Variance Portfolio, Maximum-Sharpe Portfolio, Efficient Frontier & Correlation Matrix",
        "MARKOWITZ MPT",
    )

    default_univ = ", ".join(st.session_state.watchlist[:6])
    univ_str = st.text_input("Portfolio Asset Universe (comma-separated tickers)", value=default_univ)
    univ_list = [x.strip().upper() for x in univ_str.split(",") if x.strip()]
    if len(univ_list) < 2:
        univ_list = ["AAPL", "MSFT", "NVDA", "GOOGL"]

    mc_sims = st.slider("Monte Carlo Portfolios", 400, 3000, 1200, step=200)
    prices_univ, u_src = fetch_multi_asset_closes(tuple(univ_list), start_str, end_str, force_demo=st.session_state.demo_mode)

    if prices_univ.shape[1] >= 2 and len(prices_univ) >= 30:
        mpt = optimize_markowitz_portfolios(
            prices_univ,
            risk_free_rate=float(st.session_state.risk_free_rate),
            num_portfolios=int(mc_sims),
        )
        ms = mpt["max_sharpe"]
        mv = mpt["min_var"]

        o1, o2, o3, o4 = st.columns(4)
        with o1:
            render_kpi_card("Max Sharpe Return", f"{ms['return']*100:+.2f}%", "Expected Annual Return", "pos")
        with o2:
            render_kpi_card("Max Sharpe Vol", f"{ms['vol']*100:.2f}%", f"Sharpe: {ms['sharpe']:.2f}", "pos")
        with o3:
            render_kpi_card("Min Variance Vol", f"{mv['vol']*100:.2f}%", f"Return: {mv['return']*100:+.2f}%", "neu")
        with o4:
            render_kpi_card("Universe Size", f"{len(mpt['assets'])} Assets", u_src.split(",")[0], "neu")

        # Efficient Frontier Plot
        fig_ef = go.Figure()
        fig_ef.add_trace(
            go.Scatter(
                x=mpt["mc_vols"] * 100.0,
                y=mpt["mc_rets"] * 100.0,
                mode="markers",
                name="Simulated Portfolios",
                marker=dict(
                    size=5,
                    color=mpt["mc_sharpes"],
                    colorscale="Turbo",
                    showscale=True,
                    colorbar=dict(title="Sharpe"),
                    opacity=0.65,
                ),
            )
        )
        if mpt["frontier_vols"]:
            fig_ef.add_trace(
                go.Scatter(
                    x=np.array(mpt["frontier_vols"]) * 100.0,
                    y=np.array(mpt["frontier_rets"]) * 100.0,
                    mode="lines",
                    name="Efficient Frontier",
                    line=dict(color="#00e5ff", width=3),
                )
            )
        fig_ef.add_trace(
            go.Scatter(
                x=[ms["vol"] * 100.0],
                y=[ms["return"] * 100.0],
                mode="markers",
                name="Max Sharpe Portfolio",
                marker=dict(size=14, color="#10b981", symbol="star"),
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=[mv["vol"] * 100.0],
                y=[mv["return"] * 100.0],
                mode="markers",
                name="Min Variance Portfolio",
                marker=dict(size=13, color="#f59e0b", symbol="diamond"),
            )
        )
        fig_ef.update_layout(
            template=plotly_tpl,
            height=460,
            xaxis_title="Annualized Volatility (%)",
            yaxis_title="Expected Annual Return (%)",
        )
        st.plotly_chart(fig_ef, use_container_width=True)

        # Weights table + Correlation heatmap
        w_col, c_col = st.columns(2)
        with w_col:
            st.subheader("Optimal Portfolio Weights")
            weights_df = pd.DataFrame(
                {
                    "Asset": mpt["assets"],
                    "Max Sharpe Weight (%)": np.round(ms["weights"] * 100.0, 2),
                    "Min Variance Weight (%)": np.round(mv["weights"] * 100.0, 2),
                }
            )
            st.dataframe(weights_df, use_container_width=True, hide_index=True)

        with c_col:
            st.subheader("Return Correlation Heatmap")
            corr = mpt["corr_matrix"]
            fig_corr = go.Figure(
                go.Heatmap(
                    z=corr.values,
                    x=corr.columns,
                    y=corr.index,
                    colorscale="RdBu",
                    zmid=0.0,
                    text=np.round(corr.values, 2),
                    texttemplate="%{text}",
                )
            )
            fig_corr.update_layout(template=plotly_tpl, height=360)
            st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.warning("Select at least two valid tickers with sufficient historical overlap.")

    render_disclaimer()


# ------------------------------------------------------------------------------
# 8. RISK ANALYTICS
# ------------------------------------------------------------------------------
elif selected_page == "8. Risk Analytics":
    render_hero(
        f"Quantitative Risk Analytics — {active_ticker} vs. {st.session_state.selected_benchmark}",
        "Value at Risk (VaR), Conditional VaR (CVaR / Expected Shortfall), Beta, Alpha & Drawdown Profile",
        "RISK ENGINE",
    )

    conf_pct = st.select_slider("Confidence Level", options=[90, 95, 99], value=95)
    b_df_risk, _ = fetch_ohlcv_data(bench_ticker, start_str, end_str, force_demo=st.session_state.demo_mode)
    b_ret = b_df_risk["Close"].pct_change().dropna()
    a_ret = main_df["Close"].pct_change().dropna()

    risk_res = compute_risk_analytics(a_ret, b_ret, confidence=conf_pct / 100.0)

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card(f"Historical VaR ({conf_pct}%)", f"{risk_res['hist_var_daily']*100:.2f}%", "Daily Tail Threshold", "neg")
    with r2:
        render_kpi_card(f"Conditional VaR ({conf_pct}%)", f"{risk_res['hist_cvar_daily']*100:.2f}%", "Expected Shortfall", "neg")
    with r3:
        render_kpi_card("Beta vs Benchmark", f"{risk_res['beta']:.2f}", f"R²: {risk_res['r_squared']:.2f}", "neu")
    with r4:
        render_kpi_card("Annualized Alpha", f"{risk_res['ann_alpha']*100:+.2f}%", f"Max DD: {risk_res['max_drawdown']*100:.2f}%", "pos" if risk_res["ann_alpha"] >= 0 else "neg")

    fig_dd = go.Figure(
        go.Scatter(
            x=risk_res["drawdown"].index,
            y=risk_res["drawdown"].values * 100.0,
            mode="lines",
            fill="tozeroy",
            line=dict(color="#f43f5e", width=2),
            name="Drawdown (%)",
        )
    )
    fig_dd.update_layout(template=plotly_tpl, height=380, title=f"{active_ticker} Underwater / Drawdown Curve (%)", yaxis_title="Drawdown (%)")
    st.plotly_chart(fig_dd, use_container_width=True)
    render_disclaimer()


# ------------------------------------------------------------------------------
# 9. PREDICTIVE ANALYTICS
# ------------------------------------------------------------------------------
elif selected_page == "9. Predictive Analytics":
    render_hero(
        f"AI Predictive Analytics & Regime Modeling — {active_ticker}",
        "Chronological Train/Test Split, Trend Classification, Volatility Forecast & Market Regimes",
        "AI FORECASTING",
    )

    ml_c1, ml_c2 = st.columns(2)
    with ml_c1:
        ml_model = st.selectbox(
            "Select Predictive Model",
            ["XGBoost", "Random Forest", "Linear Regression", "Neural Sequence (LSTM-Style MLP)"],
        )
    with ml_c2:
        test_split_pct = st.slider("Chronological Test Split (%)", 15, 40, 25, step=5) / 100.0

    pred_out = run_predictive_models(ind_df, ml_model, test_ratio=test_split_pct)
    if "error" in pred_out:
        st.warning(pred_out["error"])
    else:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Test Directional Acc.", f"{pred_out['acc']*100:.1f}%", f"F1 Score: {pred_out['f1']:.2f}", "pos" if pred_out["acc"] >= 0.5 else "neu")
        with m2:
            render_kpi_card("Test Return RMSE", f"{pred_out['rmse']*100:.2f}%", f"MAE: {pred_out['mae']*100:.2f}%", "neu")
        with m3:
            render_kpi_card("Next-Bar Up Prob.", f"{pred_out['next_up_prob']*100:.1f}%", f"Forecast Vol: {pred_out['next_ann_vol_pct']:.1f}%", "pos" if pred_out["next_up_prob"] >= 0.5 else "neg")
        with m4:
            render_kpi_card("Current Regime", pred_out["current_regime"], f"Test R²: {pred_out['r2']:+.3f}", "neu")

        # Out-of-sample test fit + 10-day forward cone
        fig_pred = go.Figure()
        fig_pred.add_trace(
            go.Scatter(
                x=pred_out["actual_close_test"].index,
                y=pred_out["actual_close_test"].values,
                mode="lines",
                name="Actual Test Close ($)",
                line=dict(color="#00e5ff", width=2.2),
            )
        )
        fig_pred.add_trace(
            go.Scatter(
                x=pred_out["pred_close_test"].index,
                y=pred_out["pred_close_test"].values,
                mode="lines",
                name=f"{ml_model} Test Fit ($)",
                line=dict(color="#f59e0b", width=1.8, dash="dash"),
            )
        )
        fig_pred.add_trace(
            go.Scatter(
                x=pred_out["future_dates"],
                y=pred_out["forecast_prices"],
                mode="lines+markers",
                name="10D Research Forecast",
                line=dict(color="#10b981", width=2.5),
            )
        )
        fig_pred.add_trace(
            go.Scatter(
                x=list(pred_out["future_dates"]) + list(reversed(pred_out["future_dates"])),
                y=list(pred_out["upper_cone"]) + list(reversed(pred_out["lower_cone"])),
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.14)",
                line=dict(color="rgba(16, 185, 129, 0)"),
                name="Forecast Uncertainty Band",
            )
        )
        fig_pred.update_layout(
            template=plotly_tpl,
            height=450,
            title=f"{active_ticker} Out-of-Sample Fit & 10-Day Forecast ({ml_model})",
            yaxis_title="Price ($)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        # Volatility forecast chart
        fig_pvol = go.Figure()
        fig_pvol.add_trace(
            go.Scatter(
                x=pred_out["actual_vol_test"].index,
                y=pred_out["actual_vol_test"].values * 100.0,
                mode="lines",
                name="Realized Vol (%)",
                line=dict(color="#8b5cf6", width=2),
            )
        )
        fig_pvol.add_trace(
            go.Scatter(
                x=pred_out["pred_vol_test"].index,
                y=pred_out["pred_vol_test"].values * 100.0,
                mode="lines",
                name="Predicted Vol (%)",
                line=dict(color="#ec4899", width=1.8, dash="dot"),
            )
        )
        fig_pvol.update_layout(template=plotly_tpl, height=320, title="Out-of-Sample Volatility Forecast (%)", yaxis_title="Ann. Vol (%)")
        st.plotly_chart(fig_pvol, use_container_width=True)

    render_disclaimer()


# ------------------------------------------------------------------------------
# 10. STRATEGY COMPARISON
# ------------------------------------------------------------------------------
elif selected_page == "10. Strategy Comparison":
    render_hero(
        f"Multi-Strategy Benchmark & Ranking — {active_ticker}",
        "Side-by-Side Equity Curves, Drawdowns, Risk-Adjusted Rankings & Best Strategy Selection",
        "STRATEGY RANKING",
    )

    selected_strats = st.multiselect(
        "Select Strategies to Compare",
        STRATEGY_TYPES,
        default=STRATEGY_TYPES[:4],
    )
    rank_metric = st.selectbox("Rank Strategies By", ["Sharpe Ratio", "Total Return (%)", "Sortino Ratio", "Calmar Ratio"])

    if len(selected_strats) >= 1:
        results_map = {}
        comp_rows = []
        fig_cmp = go.Figure()
        fig_dd_cmp = go.Figure()

        for s_name in selected_strats:
            r_obj = run_backtest(
                main_df,
                s_name,
                {"allow_short": False},
                initial_capital=100000.0,
                commission_bps=float(st.session_state.default_fee_bps),
                slippage_bps=float(st.session_state.default_slippage_bps),
                risk_free_rate=float(st.session_state.risk_free_rate),
            )
            results_map[s_name] = r_obj
            comp_rows.append(
                {
                    "Strategy": s_name,
                    "Total Return (%)": round(r_obj["total_return"] * 100.0, 2),
                    "CAGR (%)": round(r_obj["cagr"] * 100.0, 2),
                    "Sharpe Ratio": round(r_obj["sharpe"], 2),
                    "Sortino Ratio": round(r_obj["sortino"], 2),
                    "Max Drawdown (%)": round(r_obj["max_drawdown"] * 100.0, 2),
                    "Calmar Ratio": round(r_obj["calmar"], 2),
                    "Win Rate (%)": round(r_obj["win_rate"] * 100.0, 1),
                    "Profit Factor": round(r_obj["profit_factor"], 2),
                }
            )
            fig_cmp.add_trace(
                go.Scatter(
                    x=r_obj["equity_curve"].index,
                    y=r_obj["equity_curve"].values,
                    mode="lines",
                    name=s_name,
                )
            )
            fig_dd_cmp.add_trace(
                go.Scatter(
                    x=r_obj["drawdown"].index,
                    y=r_obj["drawdown"].values * 100.0,
                    mode="lines",
                    name=s_name,
                )
            )

        cmp_df = pd.DataFrame(comp_rows).sort_values(by=rank_metric, ascending=False).reset_index(drop=True)
        cmp_df.index = cmp_df.index + 1
        top_strat = cmp_df.iloc[0]["Strategy"]
        st.success(f"Top Ranked Strategy by **{rank_metric}**: **{top_strat}**")
        st.dataframe(cmp_df, use_container_width=True)

        fig_cmp.update_layout(template=plotly_tpl, height=400, title="Strategy Equity Curves ($100k Start)", yaxis_title="Equity ($)", hovermode="x unified")
        st.plotly_chart(fig_cmp, use_container_width=True)

        fig_dd_cmp.update_layout(template=plotly_tpl, height=320, title="Strategy Drawdowns (%)", yaxis_title="Drawdown (%)", hovermode="x unified")
        st.plotly_chart(fig_dd_cmp, use_container_width=True)

    render_disclaimer()


# ------------------------------------------------------------------------------
# 11. PAPER TRADING
# ------------------------------------------------------------------------------
elif selected_page == "11. Paper Trading":
    render_hero(
        "Interactive Paper Trading Simulator",
        "Simulated Cash Account, Buy/Sell Execution, Realized & Unrealized P&L, Holdings & Trade Log",
        "PAPER SIMULATOR",
    )

    curr_px = float(main_df["Close"].iloc[-1])
    holdings = st.session_state.paper_holdings
    cash_bal = float(st.session_state.paper_cash)

    # Calculate holdings market value and unrealized P&L
    holdings_rows = []
    unrealized_total = 0.0
    holdings_mkt_val = 0.0
    for t_sym, h_info in holdings.items():
        sh = float(h_info["shares"])
        avg_c = float(h_info["avg_cost"])
        if sh > 1e-6:
            t_df, _ = fetch_ohlcv_data(t_sym, start_str, end_str, force_demo=st.session_state.demo_mode)
            m_px = float(t_df["Close"].iloc[-1]) if not t_df.empty else avg_c
            mkt_val = sh * m_px
            unrl = (m_px - avg_c) * sh
            unrl_pct = ((m_px - avg_c) / avg_c) * 100.0 if avg_c > 0 else 0.0
            holdings_mkt_val += mkt_val
            unrealized_total += unrl
            holdings_rows.append(
                {
                    "Ticker": t_sym,
                    "Shares": round(sh, 4),
                    "Avg Cost ($)": round(avg_c, 2),
                    "Market Price ($)": round(m_px, 2),
                    "Market Value ($)": round(mkt_val, 2),
                    "Unrealized P&L ($)": round(unrl, 2),
                    "Unrealized Return (%)": round(unrl_pct, 2),
                }
            )

    total_nav = cash_bal + holdings_mkt_val
    total_pnl_vs_start = total_nav - float(st.session_state.paper_initial_cash)
    realized_total = sum(float(tr.get("Realized P&L ($)", 0.0)) for tr in st.session_state.paper_trades if tr.get("Side") == "SELL")

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("Total Portfolio NAV", f"${total_nav:,.2f}", f"{total_pnl_vs_start:+,.2f} vs Start", "pos" if total_pnl_vs_start >= 0 else "neg")
    with p2:
        render_kpi_card("Available Cash", f"${cash_bal:,.2f}", f"Holdings: ${holdings_mkt_val:,.2f}", "neu")
    with p3:
        render_kpi_card("Unrealized P&L", f"${unrealized_total:+,.2f}", "Open Positions", "pos" if unrealized_total >= 0 else "neg")
    with p4:
        render_kpi_card("Realized P&L", f"${realized_total:+,.2f}", f"Orders: {len(st.session_state.paper_trades)}", "pos" if realized_total >= 0 else "neg")

    # Order ticket
    st.subheader(f"Order Ticket — {active_ticker} (Ref Price: ${curr_px:,.2f})")
    o_col1, o_col2, o_col3, o_col4 = st.columns([1.2, 1.3, 1.3, 1.2])
    with o_col1:
        order_side = st.selectbox("Side", ["BUY", "SELL"])
    with o_col2:
        order_mode = st.selectbox("Order Sizing", ["Dollar Amount ($)", "Share Quantity"])
    with o_col3:
        if order_mode == "Dollar Amount ($)":
            order_amt = st.number_input("Amount ($)", min_value=10.0, value=10000.0, step=500.0)
            order_shares = order_amt / max(curr_px, 1e-6)
        else:
            order_shares = st.number_input("Shares", min_value=0.01, value=25.0, step=1.0)
            order_amt = order_shares * curr_px
    with o_col4:
        st.markdown("<br>", unsafe_allow_html=True)
        submit_order = st.button("Execute Paper Order", type="primary", use_container_width=True)

    if submit_order:
        if order_side == "BUY":
            if cash_bal >= order_amt and order_shares > 0:
                prev_h = holdings.get(active_ticker, {"shares": 0.0, "avg_cost": 0.0})
                new_sh = float(prev_h["shares"]) + float(order_shares)
                new_avg = (
                    (float(prev_h["shares"]) * float(prev_h["avg_cost"]) + order_amt) / new_sh
                    if new_sh > 0
                    else curr_px
                )
                holdings[active_ticker] = {"shares": new_sh, "avg_cost": new_avg}
                st.session_state.paper_cash = cash_bal - order_amt
                st.session_state.paper_trades.append(
                    {
                        "Time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Ticker": active_ticker,
                        "Side": "BUY",
                        "Shares": round(float(order_shares), 4),
                        "Price ($)": round(curr_px, 2),
                        "Total ($)": round(order_amt, 2),
                        "Realized P&L ($)": 0.0,
                    }
                )
                st.success(f"Bought {order_shares:.4f} {active_ticker} @ ${curr_px:,.2f}")
                st.rerun()
            else:
                st.error("Insufficient cash balance for this BUY order.")
        else:  # SELL
            prev_h = holdings.get(active_ticker, {"shares": 0.0, "avg_cost": 0.0})
            avail_sh = float(prev_h["shares"])
            sell_sh = min(float(order_shares), avail_sh)
            if sell_sh > 1e-6:
                proceeds = sell_sh * curr_px
                realized = (curr_px - float(prev_h["avg_cost"])) * sell_sh
                rem_sh = avail_sh - sell_sh
                if rem_sh <= 1e-6:
                    holdings.pop(active_ticker, None)
                else:
                    holdings[active_ticker] = {"shares": rem_sh, "avg_cost": float(prev_h["avg_cost"])}
                st.session_state.paper_cash = cash_bal + proceeds
                st.session_state.paper_trades.append(
                    {
                        "Time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Ticker": active_ticker,
                        "Side": "SELL",
                        "Shares": round(sell_sh, 4),
                        "Price ($)": round(curr_px, 2),
                        "Total ($)": round(proceeds, 2),
                        "Realized P&L ($)": round(realized, 2),
                    }
                )
                st.success(f"Sold {sell_sh:.4f} {active_ticker} @ ${curr_px:,.2f} (Realized P&L: ${realized:+,.2f})")
                st.rerun()
            else:
                st.error(f"No available shares of {active_ticker} to sell.")

    st.subheader("Current Portfolio Holdings")
    if holdings_rows:
        st.dataframe(pd.DataFrame(holdings_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No open equity positions. Use the order ticket above to simulate a buy order.")

    st.subheader("Paper Trading Execution History")
    if st.session_state.paper_trades:
        st.dataframe(pd.DataFrame(st.session_state.paper_trades)[::-1], use_container_width=True, hide_index=True)
    else:
        st.caption("No simulated trades executed yet.")

    render_disclaimer()


# ------------------------------------------------------------------------------
# 12. SETTINGS
# ------------------------------------------------------------------------------
elif selected_page == "12. Settings":
    render_hero(
        "Platform Configuration & Simulation Controls",
        "Theme Selection, Data Mode (Live vs. Demo Fallback), Risk-Free Rate, Costs & Reset",
        "SETTINGS",
    )

    s1, s2 = st.columns(2)
    with s1:
        theme_sel = st.selectbox("Visual Theme", ["Dark Terminal", "Light Institutional"], index=0 if st.session_state.theme_mode == "Dark Terminal" else 1)
        st.session_state.theme_mode = theme_sel

        demo_sel = st.toggle("Force Demo / Simulated Market Data", value=bool(st.session_state.demo_mode))
        st.session_state.demo_mode = demo_sel

    with s2:
        rf_val = st.slider("Risk-Free Rate (%)", 0.0, 10.0, float(st.session_state.risk_free_rate * 100.0), step=0.25) / 100.0
        st.session_state.risk_free_rate = rf_val

        fee_val = st.number_input("Default Commission (bps)", 0.0, 100.0, float(st.session_state.default_fee_bps), step=1.0)
        slip_val = st.number_input("Default Slippage (bps)", 0.0, 100.0, float(st.session_state.default_slippage_bps), step=1.0)
        st.session_state.default_fee_bps = float(fee_val)
        st.session_state.default_slippage_bps = float(slip_val)

    st.markdown("---")
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        reset_cap = st.number_input("Reset Paper Capital ($)", min_value=1000.0, value=100000.0, step=10000.0)
        if st.button("Reset Paper Trading Account"):
            st.session_state.paper_cash = float(reset_cap)
            st.session_state.paper_initial_cash = float(reset_cap)
            st.session_state.paper_holdings = {}
            st.session_state.paper_trades = []
            st.success("Paper trading account reset.")
            st.rerun()

    with r_col2:
        if st.button("Clear Data Cache & Saved Backtests"):
            st.cache_data.clear()
            st.session_state.saved_backtests = {}
            st.success("Cleared cached market data and saved backtests.")
            st.rerun()

    render_disclaimer()
