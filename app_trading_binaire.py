```python
"""
Application web Streamlit pour l'analyse de marchés (Forex & Indices synthétiques)
et la génération de signaux binaires CALL/PUT via LightGBM + critère de Kelly.

Prérequis :
    pip install streamlit numpy pandas lightgbm scikit-learn websocket-client yfinance requests plotly

Lancement :
    streamlit run app_trading_binaire.py
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import requests
import streamlit as st
from sklearn.metrics import roc_auc_score

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import websocket
    HAS_WS = True
except ImportError:
    HAS_WS = False

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False


FOREX_PAIRS = {
    "EUR/USD": {"yf": "EURUSD=X", "td": "EUR/USD"},
    "GBP/USD": {"yf": "GBPUSD=X", "td": "GBP/USD"},
    "USD/JPY": {"yf": "USDJPY=X", "td": "USD/JPY"},
    "EUR/JPY": {"yf": "EURJPY=X", "td": "EUR/JPY"},
    "AUD/USD": {"yf": "AUDUSD=X", "td": "AUD/USD"},
    "USD/CHF": {"yf": "USDCHF=X", "td": "USD/CHF"},
}

SYNTHETIC_INDICES = {
    "Volatility 75 Index": "R_75",
    "Volatility 100 Index": "R_100",
    "Volatility 50 Index": "R_50",
    "Volatility 25 Index": "R_25",
    "Volatility 10 Index": "R_10",
    "Boom 1000 Index": "BOOM1000",
    "Crash 1000 Index": "CRASH1000",
}

TIMEFRAMES = {
    "1 minute": {"seconds": 60, "yf": "1m", "td": "1min", "yf_period": "5d"},
    "5 minutes": {"seconds": 300, "yf": "5m", "td": "5min", "yf_period": "30d"},
    "15 minutes": {"seconds": 900, "yf": "15m", "td": "15min", "yf_period": "60d"},
}


def fetch_deriv_candles(symbol: str, granularity: int, count: int = 2500, app_id: str = "1089") -> pd.DataFrame:
    """Récupère les bougies OHLC via l'API WebSocket publique de Deriv."""
    if not HAS_WS:
        raise RuntimeError("Le paquet 'websocket-client' est requis pour Deriv : pip install websocket-client")

    url = f"wss://ws.derivws.com/websockets/v3?app_id={app_id}"
    ws = websocket.create_connection(url, timeout=15)
    try:
        payload = {
            "ticks_history": symbol,
            "adjust_start_time": 1,
            "count": count,
            "end": "latest",
            "granularity": granularity,
            "style": "candles",
        }
        ws.send(json.dumps(payload))
        raw = json.loads(ws.recv())
    finally:
        ws.close()

    if "error" in raw:
        raise RuntimeError(f"Erreur API Deriv : {raw['error'].get('message', 'Inconnue')}")

    candles = raw.get("candles", [])
    if not candles:
        raise RuntimeError("Aucune bougie reçue depuis Deriv.")

    df = pd.DataFrame(candles)
    df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["volume"] = 1.0  # Les indices synthétiques Deriv ne publient pas de volume réel
    return df[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)


def fetch_forex_candles(
    pair_name: str,
    tf_info: dict[str, object],
    twelve_data_key: str = "",
) -> pd.DataFrame:
    """Récupère les bougies Forex via Twelve Data (si clé fournie) ou Yahoo Finance."""
    pair_cfg = FOREX_PAIRS[pair_name]

    if twelve_data_key.strip():
        resp = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": pair_cfg["td"],
                "interval": tf_info["td"],
                "outputsize": 2500,
                "apikey": twelve_data_key.strip(),
            },
            timeout=15,
        )
        data = resp.json()
        if "values" not in data:
            raise RuntimeError(f"Erreur Twelve Data : {data.get('message', 'Réponse invalide')}")
        df = pd.DataFrame(data["values"])
        df["timestamp"] = pd.to_datetime(df["datetime"])
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(float) if "volume" in df.columns else 1.0
        return df[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)

    if not HAS_YF:
        raise RuntimeError("Installez 'yfinance' (pip install yfinance) ou renseignez une clé Twelve Data.")

    ticker = yf.Ticker(pair_cfg["yf"])
    df = ticker.history(period=str(tf_info["yf_period"]), interval=str(tf_info["yf"]))
    if df.empty:
        raise RuntimeError("Aucune donnée Forex retournée par Yahoo Finance.")
    df = df.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(
        columns={
            ts_col: "timestamp",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    df["volume"] = df["volume"].replace(0, 1.0).fillna(1.0)
    return df[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construit les indicateurs techniques strictement causaux."""
    data = df.copy()
    close = data["close"]

    for lag in (1, 2, 3, 5, 10):
        data[f"ret_{lag}"] = np.log(close / close.shift(lag))

    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    data["ema_9"] = ema_9
    data["ema_21"] = ema_21
    data["ema9_dist"] = (close - ema_9) / ema_9
    data["ema21_dist"] = (close - ema_21) / ema_21
    data["ema_cross"] = (ema_9 - ema_21) / ema_50

    data["rsi_7"] = compute_rsi(close, 7)
    data["rsi_14"] = compute_rsi(close, 14)
    data["atr_norm"] = compute_atr(data, 14) / close

    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    bb_upper = sma_20 + 2.0 * std_20
    bb_lower = sma_20 - 2.0 * std_20
    data["bb_width"] = (bb_upper - bb_lower) / sma_20
    data["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)

    candle_range = (data["high"] - data["low"]).replace(0.0, np.nan)
    data["body_ratio"] = (close - data["open"]) / candle_range
    data["upper_wick"] = (data["high"] - np.maximum(data["open"], close)) / candle_range
    data["lower_wick"] = (np.minimum(data["open"], close) - data["low"]) / candle_range

    ts = pd.to_datetime(data["timestamp"])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    data["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    data["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    feature_cols = [
        c
        for c in data.columns
        if c not in {"timestamp", "open", "high", "low", "close", "volume", "ema_9", "ema_21"}
    ]
    return data, feature_cols


def train_and_predict(
    df: pd.DataFrame,
    horizon: int,
    payout: float,
    conf_threshold: float,
    kelly_fraction: float,
) -> dict[str, object]:
    """Évalue le modèle sur les dernières bougies hors-échantillon et prédit la bougie courante."""
    feat_df, feature_cols = build_features(df)
    feat_df["target"] = (feat_df["close"].shift(-horizon) > feat_df["close"]).astype(float)

    # Dernière bougie complète disponible pour la prédiction en direct
    live_row = feat_df.dropna(subset=feature_cols).iloc[[-1]]
    train_pool = feat_df.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
    train_pool["target"] = train_pool["target"].astype(int)

    if len(train_pool) < 400:
        raise RuntimeError(f"Historique insuffisant ({len(train_pool)} bougies valides, minimum 400).")

    # Validation rapide sur les 25 % les plus récents (avec purge de `horizon` bougies)
    val_size = max(100, int(len(train_pool) * 0.25))
    split_idx = len(train_pool) - val_size - horizon
    X_sub = train_pool.loc[: split_idx - 1, feature_cols]
    y_sub = train_pool.loc[: split_idx - 1, "target"]
    X_val = train_pool.loc[split_idx + horizon :, feature_cols]
    y_val = train_pool.loc[split_idx + horizon :, "target"]

    params = dict(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=35,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )

    val_model = lgb.LGBMClassifier(**params)
    val_model.fit(X_sub, y_sub)
    val_proba = val_model.predict_proba(X_val)[:, 1]
    oos_auc = roc_auc_score(y_val, val_proba)

    # Taux de réussite OOS filtré au seuil de confiance
    mask_call = val_proba >= conf_threshold
    mask_put = (1.0 - val_proba) >= conf_threshold
    mask_any = mask_call | mask_put
    if mask_any.sum() > 0:
        preds_bin = np.where(mask_call[mask_any], 1, 0)
        oos_win_rate = float((preds_bin == y_val.values[mask_any]).mean() * 100.0)
        oos_trades = int(mask_any.sum())
    else:
        oos_win_rate = 0.0
        oos_trades = 0

    # Ré-entraînement final sur tout l'historique disponible avant la prédiction live
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(train_pool[feature_cols], train_pool["target"])
    proba_up = float(final_model.predict_proba(live_row[feature_cols])[0, 1])
    proba_down = 1.0 - proba_up

    if proba_up >= conf_threshold:
        signal = "CALL (Hausse)"
        win_prob = proba_up
    elif proba_down >= conf_threshold:
        signal = "PUT (Baisse)"
        win_prob = proba_down
    else:
        signal = "NEUTRE (Attendre)"
        win_prob = max(proba_up, proba_down)

    f_star = win_prob - (1.0 - win_prob) / payout
    stake_pct = min(0.05, max(0.0, f_star * kelly_fraction)) if signal != "NEUTRE (Attendre)" else 0.0

    return {
        "signal": signal,
        "proba_up": proba_up,
        "proba_down": proba_down,
        "win_prob": win_prob,
        "stake_pct": stake_pct,
        "oos_auc": oos_auc,
        "oos_win_rate": oos_win_rate,
        "oos_trades": oos_trades,
        "last_close": float(live_row["close"].iloc[0]),
        "last_time": live_row["timestamp"].iloc[0],
        "chart_df": feat_df.tail(120),
    }


def main() -> None:
    st.set_page_config(page_title="Bot Prédiction Options Binaires", layout="wide")
    st.title("Analyseur & Prédiction Options Binaires (LightGBM + Kelly)")

    with st.sidebar:
        st.header("Paramètres du marché")
        category = st.radio("Catégorie", ["Forex", "Indices synthétiques (Deriv)"])

        if category == "Forex":
            asset_label = st.selectbox("Paire Forex", list(FOREX_PAIRS.keys()))
            td_key = st.text_input("Clé API Twelve Data (optionnel)", type="password")
            deriv_app_id = "1089"
        else:
            asset_label = st.selectbox("Indice synthétique", list(SYNTHETIC_INDICES.keys()))
            td_key = ""
            deriv_app_id = st.text_input("App ID Deriv", value="1089")

        tf_label = st.selectbox("Timeframe des bougies", list(TIMEFRAMES.keys()), index=1)
        tf_info = TIMEFRAMES[tf_label]

        st.header("Paramètres du modèle")
        horizon = st.slider("Horizon d'expiration (bougies)", 1, 10, 3)
        payout = st.slider("Rendement courtier (payout)", 0.65, 0.95, 0.80, step=0.01)
        conf_threshold = st.slider("Seuil de confiance minimal", 0.52, 0.75, 0.58, step=0.01)
        kelly_fraction = st.slider("Fraction de Kelly", 0.10, 0.50, 0.25, step=0.05)
        capital = st.number_input("Capital de référence ($)", min_value=50.0, value=1000.0, step=50.0)

    exp_minutes = int((tf_info["seconds"] * horizon) // 60)
    breakeven = (1.0 / (1.0 + payout)) * 100.0
    st.caption(
        f"Actif : **{asset_label}** | Timeframe : **{tf_label}** | "
        f"Expiration cible : **{exp_minutes} min** | Seuil d'équilibre : **{breakeven:.2f} %**"
    )

    if st.button("Analyser le marché et prédire", type="primary", use_container_width=True):
        with st.spinner("Récupération des bougies et entraînement LightGBM..."):
            try:
                if category == "Forex":
                    df = fetch_forex_candles(asset_label, tf_info, twelve_data_key=td_key)
                else:
                    symbol = SYNTHETIC_INDICES[asset_label]
                    df = fetch_deriv_candles(symbol, int(tf_info["seconds"]), app_id=deriv_app_id)

                res = train_and_predict(
                    df=df,
                    horizon=horizon,
                    payout=payout,
                    conf_threshold=conf_threshold,
                    kelly_fraction=kelly_fraction,
                )
            except Exception as exc:
                st.error(f"Impossible d'exécuter l'analyse : {exc}")
                return

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Signal prédit", str(res["signal"]))
        col2.metric("Confiance (Hausse / Baisse)", f"{res['proba_up']*100:.1f}% / {res['proba_down']*100:.1f}%")
        stake_amount = capital * float(res["stake_pct"])
        col3.metric("Mise Kelly conseillée", f"${stake_amount:.2f} ({float(res['stake_pct'])*100:.2f}%)")
        col4.metric("Taux OOS récent", f"{res['oos_win_rate']:.1f}% ({res['oos_trades']} trades)")

        st.info(
            f"Dernière bougie clôturée : **{res['last_time']}** à **{res['last_close']:.5f}** | "
            f"ROC-AUC validation récente : **{res['oos_auc']:.4f}** | Expiration : **{exp_minutes} minutes**."
        )

        chart_df = res["chart_df"]
        if HAS_PLOTLY:
            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=chart_df["timestamp"],
                    open=chart_df["open"],
                    high=chart_df["high"],
                    low=chart_df["low"],
                    close=chart_df["close"],
                    name=asset_label,
                )
            )
            fig.add_trace(go.Scatter(x=chart_df["timestamp"], y=chart_df["ema_9"], name="EMA 9", line=dict(width=1.5)))
            fig.add_trace(go.Scatter(x=chart_df["timestamp"], y=chart_df["ema_21"], name="EMA 21", line=dict(width=1.5)))
            fig.update_layout(xaxis_rangeslider_visible=False, height=450, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.line_chart(chart_df.set_index("timestamp")[["close", "ema_9", "ema_21"]])


if __name__ == "__main__":
    main()
```
