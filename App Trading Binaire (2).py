"""
Application web Streamlit (optimisée mobile) pour l'analyse de marchés
(Forex & Indices synthétiques Deriv), le scan multi-actifs et la génération
de signaux binaires CALL/PUT via LightGBM + critère de Kelly.

Prérequis :
    pip install streamlit numpy pandas lightgbm scikit-learn websocket-client yfinance requests plotly

Lancement :
    streamlit run app_trading_binaire.py
"""

from __future__ import annotations

import datetime as dt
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


LOCAL_TZ = dt.timezone(dt.timedelta(hours=1))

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
    "1 min": {"seconds": 60, "yf": "1m", "td": "1min", "yf_period": "5d"},
    "5 min": {"seconds": 300, "yf": "5m", "td": "5min", "yf_period": "30d"},
    "15 min": {"seconds": 900, "yf": "15m", "td": "15min", "yf_period": "60d"},
}


def to_local_time(ts_val: object) -> pd.Timestamp:
    """Convertit un horodatage en heure locale UTC+1."""
    ts = pd.Timestamp(ts_val)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert(LOCAL_TZ)


def fetch_deriv_candles(symbol: str, granularity: int, count: int = 2000, app_id: str = "1089") -> pd.DataFrame:
    """Récupère les bougies OHLC via l'API WebSocket publique de Deriv."""
    if not HAS_WS:
        raise RuntimeError("Paquet 'websocket-client' manquant : pip install websocket-client")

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
    df["volume"] = 1.0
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
                "outputsize": 2000,
                "apikey": twelve_data_key.strip(),
            },
            timeout=15,
        )
        data = resp.json()
        if "values" not in data:
            raise RuntimeError(f"Erreur Twelve Data : {data.get('message', 'Réponse invalide')}")
        df = pd.DataFrame(data["values"])
        df["timestamp"] = pd.to_datetime(df["datetime"], utc=True)
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(float) if "volume" in df.columns else 1.0
        return df[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)

    if not HAS_YF:
        raise RuntimeError("Installez 'yfinance' ou renseignez une clé Twelve Data.")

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
    """Évalue le modèle hors-échantillon et prédit la dernière bougie clôturée."""
    feat_df, feature_cols = build_features(df)
    feat_df["target"] = (feat_df["close"].shift(-horizon) > feat_df["close"]).astype(float)

    live_row = feat_df.dropna(subset=feature_cols).iloc[[-1]]
    train_pool = feat_df.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
    train_pool["target"] = train_pool["target"].astype(int)

    if len(train_pool) < 350:
        raise RuntimeError(f"Historique insuffisant ({len(train_pool)} bougies valides, min 350).")

    val_size = max(80, int(len(train_pool) * 0.25))
    split_idx = len(train_pool) - val_size - horizon
    X_sub = train_pool.loc[: split_idx - 1, feature_cols]
    y_sub = train_pool.loc[: split_idx - 1, "target"]
    X_val = train_pool.loc[split_idx + horizon :, feature_cols]
    y_val = train_pool.loc[split_idx + horizon :, "target"]

    params = dict(
        n_estimators=200,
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
    oos_auc = float(roc_auc_score(y_val, val_proba))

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

    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(train_pool[feature_cols], train_pool["target"])
    proba_up = float(final_model.predict_proba(live_row[feature_cols])[0, 1])
    proba_down = 1.0 - proba_up

    if proba_up >= conf_threshold:
        signal = "CALL"
        win_prob = proba_up
    elif proba_down >= conf_threshold:
        signal = "PUT"
        win_prob = proba_down
    else:
        signal = "NEUTRE"
        win_prob = max(proba_up, proba_down)

    f_star = win_prob - (1.0 - win_prob) / payout
    stake_pct = min(0.05, max(0.0, f_star * kelly_fraction)) if signal != "NEUTRE" else 0.0

    last_local = to_local_time(live_row["timestamp"].iloc[0])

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
        "last_time_local": last_local,
        "chart_df": feat_df.tail(100),
    }


def render_signal_card(
    asset_label: str,
    res: dict[str, object],
    exp_minutes: int,
    capital: float,
) -> None:
    """Affiche une carte colorée lisible sur mobile pour le signal prédit."""
    signal = str(res["signal"])
    if signal == "CALL":
        bg, border, label = "#0f3d24", "#22c55e", "CALL (Hausse)"
    elif signal == "PUT":
        bg, border, label = "#4a1216", "#ef4444", "PUT (Baisse)"
    else:
        bg, border, label = "#1f2937", "#6b7280", "NEUTRE (Attendre)"

    last_local: pd.Timestamp = res["last_time_local"]  # type: ignore[assignment]
    expiry_local = last_local + pd.Timedelta(minutes=exp_minutes)
    stake_amount = capital * float(res["stake_pct"])
    auc_val = float(res["oos_auc"])
    auc_badge = "Correct (≥ 0.55)" if auc_val >= 0.55 else "Faible (< 0.55)"

    st.markdown(
        f"""
        <div style="background:{bg}; border:2px solid {border}; border-radius:14px; padding:16px; margin:10px 0;">
            <div style="font-size:13px; opacity:0.85;">{asset_label} • Exp. {exp_minutes} min</div>
            <div style="font-size:28px; font-weight:700; margin:4px 0 10px 0;">{label}</div>
            <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:14px;">
                <div><b>Confiance :</b> {float(res['win_prob'])*100:.1f}%</div>
                <div><b>Mise Kelly :</b> ${stake_amount:.2f} ({float(res['stake_pct'])*100:.2f}%)</div>
                <div><b>ROC-AUC :</b> {auc_val:.4f} ({auc_badge})</div>
                <div><b>Taux OOS :</b> {float(res['oos_win_rate']):.1f}% ({res['oos_trades']} trades)</div>
            </div>
            <div style="margin-top:10px; font-size:13px; opacity:0.9;">
                Bougie : <b>{last_local.strftime('%H:%M')}</b> → Expiration : <b>{expiry_local.strftime('%H:%M')} (UTC+1)</b> • Prix : <b>{float(res['last_close']):.5f}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_asset_candles(
    category: str,
    asset_label: str,
    tf_info: dict[str, object],
    td_key: str,
    deriv_app_id: str,
) -> pd.DataFrame:
    if category == "Forex":
        return fetch_forex_candles(asset_label, tf_info, twelve_data_key=td_key)
    symbol = SYNTHETIC_INDICES[asset_label]
    return fetch_deriv_candles(symbol, int(tf_info["seconds"]), app_id=deriv_app_id)


def main() -> None:
    st.set_page_config(
        page_title="Bot Binaire",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown("### Bot Prédiction Binaire")

    if "history" not in st.session_state:
        st.session_state["history"] = []

    with st.sidebar:
        st.header("Réglages avancés")
        payout = st.slider("Payout courtier", 0.65, 0.95, 0.80, step=0.01)
        conf_threshold = st.slider("Seuil de confiance", 0.52, 0.75, 0.58, step=0.01)
        kelly_fraction = st.slider("Fraction de Kelly", 0.10, 0.50, 0.25, step=0.05)
        capital = st.number_input("Capital ($)", min_value=50.0, value=1000.0, step=50.0)
        td_key = st.text_input("Clé Twelve Data (optionnel)", type="password")
        deriv_app_id = st.text_input("App ID Deriv", value="1089")

    breakeven = (1.0 / (1.0 + payout)) * 100.0
    st.caption(f"Seuil d'équilibre : **{breakeven:.2f} %** (payout {int(payout*100)} %) • Heure locale **UTC+1**")

    tab_single, tab_scanner = st.tabs(["Analyse ciblée", "Scanner multi-marchés"])

    with tab_single:
        c1, c2 = st.columns(2)
        with c1:
            category = st.selectbox("Marché", ["Forex", "Indices synthétiques (Deriv)"])
        with c2:
            if category == "Forex":
                asset_label = st.selectbox("Actif", list(FOREX_PAIRS.keys()))
            else:
                asset_label = st.selectbox("Actif", list(SYNTHETIC_INDICES.keys()))

        c3, c4 = st.columns(2)
        with c3:
            tf_label = st.selectbox("Timeframe", list(TIMEFRAMES.keys()), index=1)
        with c4:
            horizon = st.number_input("Bougies avant exp.", min_value=1, max_value=10, value=3, step=1)

        tf_info = TIMEFRAMES[tf_label]
        exp_minutes = int((int(tf_info["seconds"]) * int(horizon)) // 60)

        if st.button("Analyser et prédire", type="primary", use_container_width=True):
            with st.spinner("Analyse en cours..."):
                try:
                    df = load_asset_candles(category, asset_label, tf_info, td_key, deriv_app_id)
                    res = train_and_predict(
                        df=df,
                        horizon=int(horizon),
                        payout=payout,
                        conf_threshold=conf_threshold,
                        kelly_fraction=kelly_fraction,
                    )
                except Exception as exc:
                    st.error(f"Erreur : {exc}")
                    res = None

            if res is not None:
                render_signal_card(asset_label, res, exp_minutes, capital)

                expiry_local = res["last_time_local"] + pd.Timedelta(minutes=exp_minutes)  # type: ignore[operator]
                st.session_state["history"].insert(
                    0,
                    {
                        "Heure (UTC+1)": res["last_time_local"].strftime("%H:%M"),  # type: ignore[union-attr]
                        "Exp.": expiry_local.strftime("%H:%M"),
                        "Actif": asset_label,
                        "Signal": res["signal"],
                        "Conf.": f"{float(res['win_prob'])*100:.1f}%",
                        "AUC": f"{float(res['oos_auc']):.3f}",
                    },
                )
                st.session_state["history"] = st.session_state["history"][:15]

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
                    fig.add_trace(go.Scatter(x=chart_df["timestamp"], y=chart_df["ema_9"], name="EMA 9", line=dict(width=1.4)))
                    fig.add_trace(go.Scatter(x=chart_df["timestamp"], y=chart_df["ema_21"], name="EMA 21", line=dict(width=1.4)))
                    fig.update_layout(xaxis_rangeslider_visible=False, height=360, margin=dict(l=5, r=5, t=20, b=5))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.line_chart(chart_df.set_index("timestamp")[["close", "ema_9", "ema_21"]])

        if st.session_state["history"]:
            st.markdown("#### Historique de la session")
            st.dataframe(pd.DataFrame(st.session_state["history"]), use_container_width=True, hide_index=True)

    with tab_scanner:
        s1, s2 = st.columns(2)
        with s1:
            scan_scope = st.selectbox("Actifs à scanner", ["Forex", "Indices synthétiques (Deriv)", "Tous"])
        with s2:
            scan_tf = st.selectbox("Timeframe scan", list(TIMEFRAMES.keys()), index=1)

        min_auc = st.slider("ROC-AUC minimum affiché", 0.45, 0.65, 0.52, step=0.01)
        scan_horizon = 3
        scan_tf_info = TIMEFRAMES[scan_tf]
        scan_exp_min = int((int(scan_tf_info["seconds"]) * scan_horizon) // 60)

        if st.button("Lancer le scanner", type="primary", use_container_width=True):
            targets: list[tuple[str, str]] = []
            if scan_scope in ("Forex", "Tous"):
                targets.extend([("Forex", k) for k in FOREX_PAIRS.keys()])
            if scan_scope in ("Indices synthétiques (Deriv)", "Tous"):
                targets.extend([("Indices synthétiques (Deriv)", k) for k in SYNTHETIC_INDICES.keys()])

            rows = []
            progress = st.progress(0.0)
            for idx, (cat, name) in enumerate(targets):
                try:
                    df = load_asset_candles(cat, name, scan_tf_info, td_key, deriv_app_id)
                    res = train_and_predict(
                        df=df,
                        horizon=scan_horizon,
                        payout=payout,
                        conf_threshold=conf_threshold,
                        kelly_fraction=kelly_fraction,
                    )
                    if float(res["oos_auc"]) >= min_auc:
                        exp_t = res["last_time_local"] + pd.Timedelta(minutes=scan_exp_min)  # type: ignore[operator]
                        rows.append(
                            {
                                "Actif": name,
                                "Signal": res["signal"],
                                "Conf. (%)": round(float(res["win_prob"]) * 100.0, 1),
                                "ROC-AUC": round(float(res["oos_auc"]), 4),
                                "Kelly ($)": round(capital * float(res["stake_pct"]), 2),
                                "Exp. (UTC+1)": exp_t.strftime("%H:%M"),
                            }
                        )
                except Exception:
                    pass
                progress.progress((idx + 1) / len(targets))

            if rows:
                scan_df = pd.DataFrame(rows).sort_values(by=["ROC-AUC", "Conf. (%)"], ascending=False)
                st.dataframe(scan_df, use_container_width=True, hide_index=True)
            else:
                st.warning("Aucun actif ne dépasse le ROC-AUC minimum sélectionné.")


if __name__ == "__main__":
    main()