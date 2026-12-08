"""
Application web Streamlit pour l'analyse de marchés (Forex & Indices synthétiques)
et la génération de signaux binaires CALL/PUT via LightGBM calibré + filtre de régime + critère de Kelly.

Prérequis :
    pip install streamlit numpy pandas lightgbm scikit-learn websocket-client yfinance requests plotly

Lancement :
    streamlit run app_trading_binaire.py
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import requests
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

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
    "5 secondes": {"seconds": 5, "deriv_only": True},
    "10 secondes": {"seconds": 10, "deriv_only": True},
    "15 secondes": {"seconds": 15, "deriv_only": True},
    "30 secondes": {"seconds": 30, "deriv_only": True},
    "1 minute": {"seconds": 60, "yf": "1m", "td": "1min", "yf_period": "5d", "deriv_only": False},
    "5 minutes": {"seconds": 300, "yf": "5m", "td": "5min", "yf_period": "30d", "deriv_only": False},
    "15 minutes": {"seconds": 900, "yf": "15m", "td": "15min", "yf_period": "60d", "deriv_only": False},
}


def format_duration(total_seconds: int) -> str:
    if total_seconds < 60:
        return f"{total_seconds} s"
    if total_seconds % 60 == 0:
        return f"{total_seconds // 60} min"
    return f"{total_seconds / 60:.1f} min"


def connect_deriv_ws(app_id: str) -> "websocket.WebSocket":
    """Ouvre une connexion WebSocket Deriv avec en-têtes navigateur, tentatives multiples et bascule de domaine."""
    clean_app_id = app_id.strip() or "1089"
    endpoints = [
        f"wss://ws.derivws.com/websockets/v3?app_id={clean_app_id}",
        f"wss://ws.binaryws.com/websockets/v3?app_id={clean_app_id}",
    ]
    headers = [
        "User-Agent: Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ]

    last_exc: Exception | None = None
    for attempt in range(3):
        for url in endpoints:
            try:
                return websocket.create_connection(
                    url,
                    timeout=15,
                    origin="https://app.deriv.com",
                    header=headers,
                )
            except Exception as exc:
                last_exc = exc
        time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(
        f"Connexion WebSocket Deriv impossible après 3 tentatives (erreur Cloudflare/réseau : {last_exc}). "
        "Si le problème persiste depuis Streamlit Cloud, essayez avec un App ID personnel créé sur developers.deriv.com ou réessayez dans quelques secondes."
    )


def fetch_deriv_candles(symbol: str, granularity: int, count: int = 2500, app_id: str = "1089") -> pd.DataFrame:
    """Récupère les bougies OHLC via l'API WebSocket Deriv (>= 60s en bougies, < 60s via ré-échantillonnage de ticks)."""
    if not HAS_WS:
        raise RuntimeError("Le paquet 'websocket-client' est requis pour Deriv : pip install websocket-client")

    ws = connect_deriv_ws(app_id)

    try:
        if granularity >= 60:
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
            if "error" in raw:
                raise RuntimeError(f"Erreur API Deriv : {raw['error'].get('message', 'Inconnue')}")

            candles = raw.get("candles", [])
            if not candles:
                raise RuntimeError("Aucune bougie reçue depuis Deriv.")

            df = pd.DataFrame(candles)
            df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].astype(float)
            df["volume"] = 1.0
            return df[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)

        # Pour 5s, 10s, 15s, 30s : récupération paginée des ticks puis ré-échantillonnage OHLC
        all_prices: list[float] = []
        all_times: list[int] = []
        end_cursor: str | int = "latest"
        batches = 4  # Jusqu'à 20 000 ticks (~4 à 5 h de cotation selon l'indice)

        for _ in range(batches):
            payload = {
                "ticks_history": symbol,
                "adjust_start_time": 1,
                "count": 5000,
                "end": end_cursor,
                "style": "ticks",
            }
            ws.send(json.dumps(payload))
            raw = json.loads(ws.recv())
            if "error" in raw:
                raise RuntimeError(f"Erreur API Deriv : {raw['error'].get('message', 'Inconnue')}")

            history = raw.get("history", {})
            prices = history.get("prices", [])
            times = history.get("times", [])
            if not prices or not times:
                break

            all_prices.extend(prices)
            all_times.extend(times)
            oldest_epoch = int(times[0])
            end_cursor = oldest_epoch - 1
            if len(prices) < 5000:
                break
    finally:
        ws.close()

    if not all_prices:
        raise RuntimeError("Aucun tick reçu depuis Deriv.")

    tick_df = pd.DataFrame({"epoch": all_times, "price": all_prices})
    tick_df["price"] = tick_df["price"].astype(float)
    tick_df["timestamp"] = pd.to_datetime(tick_df["epoch"], unit="s", utc=True)
    tick_df = tick_df.drop_duplicates(subset=["epoch"]).sort_values("timestamp").set_index("timestamp")

    freq = f"{granularity}s"
    ohlc = tick_df["price"].resample(freq).ohlc()
    ohlc["volume"] = tick_df["price"].resample(freq).count().astype(float)
    ohlc = ohlc.dropna(subset=["open", "high", "low", "close"])

    # Exclut la toute dernière bougie potentiellement incomplète
    if len(ohlc) > 1:
        ohlc = ohlc.iloc[:-1]

    ohlc = ohlc.reset_index()
    return ohlc[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def fetch_forex_candles(
    pair_name: str,
    tf_info: dict[str, object],
    twelve_data_key: str = "",
) -> pd.DataFrame:
    """Récupère les bougies Forex via Twelve Data (si clé fournie) ou Yahoo Finance."""
    if tf_info.get("deriv_only"):
        raise RuntimeError("Les timeframes inférieurs à 1 minute sont réservés aux indices synthétiques Deriv.")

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


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calcule l'Average Directional Index (ADX) de manière strictement causale."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr(df, period).replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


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

    atr_14 = compute_atr(data, 14)
    atr_ma50 = atr_14.rolling(50).mean().replace(0.0, np.nan)
    data["atr_norm"] = atr_14 / close
    data["atr_ratio"] = atr_14 / atr_ma50
    data["adx_14"] = compute_adx(data, 14)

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
    hour = ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0
    data["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    data["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    feature_cols = [
        c
        for c in data.columns
        if c not in {"timestamp", "open", "high", "low", "close", "volume", "ema_9", "ema_21"}
    ]
    return data, feature_cols


def check_market_regime(
    row: pd.Series,
    adx_min: float = 20.0,
    atr_ratio_min: float = 0.7,
    atr_ratio_max: float = 2.0,
) -> tuple[bool, str]:
    """Vérifie si le régime de marché est favorable avant d'autoriser une prise d'ordre."""
    adx_val = float(row["adx_14"])
    atr_ratio = float(row["atr_ratio"])

    if np.isnan(adx_val) or np.isnan(atr_ratio):
        return False, "Indicateurs de régime incomplets"
    if adx_val < adx_min:
        return False, f"Marché sans tendance (ADX={adx_val:.1f} < {adx_min:.0f})"
    if atr_ratio < atr_ratio_min or atr_ratio > atr_ratio_max:
        return False, f"Volatilité hors zone (ratio ATR={atr_ratio:.2f})"
    return True, f"Régime favorable (ADX={adx_val:.1f}, ATR={atr_ratio:.2f})"


def train_and_predict(
    df: pd.DataFrame,
    horizon: int,
    payout: float,
    conf_threshold: float,
    kelly_fraction: float,
    use_regime_filter: bool = True,
    adx_min: float = 20.0,
    min_candles: int = 250,
) -> dict[str, object]:
    """Évalue le modèle hors-échantillon, calibre les probabilités et prédit la bougie courante."""
    feat_df, feature_cols = build_features(df)
    feat_df["target"] = (feat_df["close"].shift(-horizon) > feat_df["close"]).astype(float)

    live_row = feat_df.dropna(subset=feature_cols).iloc[[-1]]
    train_pool = feat_df.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
    train_pool["target"] = train_pool["target"].astype(int)

    if len(train_pool) < min_candles:
        raise RuntimeError(f"Historique insuffisant ({len(train_pool)} bougies valides, minimum {min_candles}).")

    val_size = max(60, int(len(train_pool) * 0.25))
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
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )

    val_base = lgb.LGBMClassifier(**params)
    val_model = CalibratedClassifierCV(val_base, method="sigmoid", cv=TimeSeriesSplit(n_splits=3))
    val_model.fit(X_sub, y_sub)
    val_proba = val_model.predict_proba(X_val)[:, 1]
    oos_auc = roc_auc_score(y_val, val_proba)

    val_rows = train_pool.loc[split_idx + horizon :]
    if use_regime_filter:
        regime_mask = (
            (val_rows["adx_14"].values >= adx_min)
            & (val_rows["atr_ratio"].values >= 0.7)
            & (val_rows["atr_ratio"].values <= 2.0)
        )
    else:
        regime_mask = np.ones(len(val_rows), dtype=bool)

    mask_call = (val_proba >= conf_threshold) & regime_mask
    mask_put = ((1.0 - val_proba) >= conf_threshold) & regime_mask
    mask_any = mask_call | mask_put
    if mask_any.sum() > 0:
        preds_bin = np.where(mask_call[mask_any], 1, 0)
        oos_win_rate = float((preds_bin == y_val.values[mask_any]).mean() * 100.0)
        oos_trades = int(mask_any.sum())
    else:
        oos_win_rate = 0.0
        oos_trades = 0

    final_base = lgb.LGBMClassifier(**params)
    final_model = CalibratedClassifierCV(final_base, method="sigmoid", cv=TimeSeriesSplit(n_splits=3))
    final_model.fit(train_pool[feature_cols], train_pool["target"])
    proba_up = float(final_model.predict_proba(live_row[feature_cols])[0, 1])
    proba_down = 1.0 - proba_up

    regime_ok, regime_reason = check_market_regime(live_row.iloc[0], adx_min=adx_min)

    if use_regime_filter and not regime_ok:
        signal = "NEUTRE (Régime bloqué)"
        win_prob = max(proba_up, proba_down)
    elif proba_up >= conf_threshold:
        signal = "CALL (Hausse)"
        win_prob = proba_up
    elif proba_down >= conf_threshold:
        signal = "PUT (Baisse)"
        win_prob = proba_down
    else:
        signal = "NEUTRE (Attendre)"
        win_prob = max(proba_up, proba_down)

    f_star = win_prob - (1.0 - win_prob) / payout
    is_trade = signal in {"CALL (Hausse)", "PUT (Baisse)"}
    stake_pct = min(0.05, max(0.0, f_star * kelly_fraction)) if is_trade else 0.0

    return {
        "signal": signal,
        "proba_up": proba_up,
        "proba_down": proba_down,
        "win_prob": win_prob,
        "stake_pct": stake_pct,
        "oos_auc": oos_auc,
        "oos_win_rate": oos_win_rate,
        "oos_trades": oos_trades,
        "regime_ok": regime_ok,
        "regime_reason": regime_reason,
        "last_close": float(live_row["close"].iloc[0]),
        "last_time": live_row["timestamp"].iloc[0],
        "chart_df": feat_df.tail(120),
    }


def main() -> None:
    st.set_page_config(page_title="Bot Prédiction Options Binaires", layout="wide")
    st.title("Analyseur & Prédiction Options Binaires (LightGBM + Régime + Kelly)")

    with st.sidebar:
        st.header("Paramètres du marché")
        category = st.radio("Catégorie", ["Indices synthétiques (Deriv)", "Forex"])

        if category == "Forex":
            asset_label = st.selectbox("Paire Forex", list(FOREX_PAIRS.keys()))
            td_key = st.text_input("Clé API Twelve Data (optionnel)", type="password")
            deriv_app_id = "1089"
            available_tfs = [k for k, v in TIMEFRAMES.items() if not v.get("deriv_only")]
            tf_label = st.selectbox("Timeframe des bougies", available_tfs, index=1)
        else:
            asset_label = st.selectbox("Indice synthétique", list(SYNTHETIC_INDICES.keys()))
            td_key = ""
            deriv_app_id = st.text_input("App ID Deriv", value="1089")
            available_tfs = list(TIMEFRAMES.keys())
            tf_label = st.selectbox("Timeframe des bougies", available_tfs, index=3)

        tf_info = TIMEFRAMES[tf_label]

        st.header("Paramètres du modèle")
        horizon = st.slider("Horizon d'expiration (bougies)", 1, 10, 3)
        payout = st.slider("Rendement courtier (payout)", 0.65, 0.95, 0.80, step=0.01)
        conf_threshold = st.slider("Seuil de confiance minimal", 0.52, 0.75, 0.62, step=0.01)
        kelly_fraction = st.slider("Fraction de Kelly", 0.10, 0.50, 0.25, step=0.05)
        capital = st.number_input("Capital de référence ($)", min_value=50.0, value=1000.0, step=50.0)

        st.header("Filtre de régime")
        use_regime_filter = st.checkbox("Activer le filtre ADX + ATR", value=True)
        adx_min = st.slider("ADX minimum (force tendance)", 12, 30, 20, step=1)

    exp_seconds = int(tf_info["seconds"]) * horizon
    exp_str = format_duration(exp_seconds)
    breakeven = (1.0 / (1.0 + payout)) * 100.0
    st.caption(
        f"Actif : **{asset_label}** | Timeframe : **{tf_label}** | "
        f"Expiration cible : **{exp_str}** | Seuil d'équilibre : **{breakeven:.2f} %**"
    )

    if st.button("Analyser le marché et prédire", type="primary", use_container_width=True):
        with st.spinner("Récupération des données et entraînement LightGBM calibré..."):
            try:
                if category == "Forex":
                    df = fetch_forex_candles(asset_label, tf_info, twelve_data_key=td_key)
                else:
                    symbol = SYNTHETIC_INDICES[asset_label]
                    df = fetch_deriv_candles(symbol, int(tf_info["seconds"]), app_id=deriv_app_id)

                min_candles = 200 if int(tf_info["seconds"]) < 60 else 400
                res = train_and_predict(
                    df=df,
                    horizon=horizon,
                    payout=payout,
                    conf_threshold=conf_threshold,
                    kelly_fraction=kelly_fraction,
                    use_regime_filter=use_regime_filter,
                    adx_min=float(adx_min),
                    min_candles=min_candles,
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

        if res["regime_ok"]:
            st.success(f"Régime : **{res['regime_reason']}**")
        else:
            st.warning(f"Régime : **{res['regime_reason']}**")

        st.info(
            f"Dernière bougie clôturée : **{res['last_time']}** à **{res['last_close']:.5f}** | "
            f"ROC-AUC validation récente : **{res['oos_auc']:.4f}** | Expiration : **{exp_str}**."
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