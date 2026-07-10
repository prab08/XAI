"""
predictor.py

AI-based traffic demand forecasting for each satellite beam.

Approach:
  - Feature engineering on time (hour-of-day cyclic encoding, day-of-week,
    lag features, rolling statistics) -- the standard, production-realistic
    way to do short-horizon telecom traffic forecasting without needing
    deep learning frameworks.
  - Per-beam Gradient Boosting Regressor (scikit-learn) as the primary model.
  - A naive seasonal baseline is also computed so users can see the AI
    model's uplift over "just repeat last week same hour".

This mirrors the real approach used in commercial SATCOM network
management systems (e.g. demand-based dynamic bandwidth allocation /
DVB-S2X beam hopping systems), which rely on gradient-boosted trees or
LSTM forecasters over engineered temporal features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


LAGS = [1, 2, 3, 6, 24]          # timesteps back to use as lag features
ROLLING_WINDOWS = [3, 6, 24]


def build_features(series: pd.Series, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Turn a raw demand series into a supervised-learning feature matrix."""
    df = pd.DataFrame({"demand": series.values}, index=timestamps)
    df["hour"] = df.index.hour + df.index.minute / 60
    df["dow"] = df.index.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    for lag in LAGS:
        df[f"lag_{lag}"] = df["demand"].shift(lag)
    for w in ROLLING_WINDOWS:
        df[f"roll_mean_{w}"] = df["demand"].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df["demand"].shift(1).rolling(w).std()

    return df


class BeamTrafficPredictor:
    """
    Trains one gradient-boosted regressor per beam and supports
    multi-step-ahead recursive forecasting.
    """

    def __init__(self, n_estimators: int = 150, max_depth: int = 3, learning_rate: float = 0.08):
        self.model_params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
        )
        self.models: dict[str, GradientBoostingRegressor] = {}
        self.metrics: dict[str, dict] = {}
        self.feature_cols: list[str] = []

    def fit(self, history: pd.DataFrame) -> dict:
        """
        history: tidy df with columns [timestamp, beam_id, demand_mbps]
        Trains a model per beam_id and records holdout MAE/RMSE + a
        naive-seasonal baseline for comparison.
        """
        self.metrics = {}
        for beam_id, g in history.groupby("beam_id"):
            g = g.sort_values("timestamp")
            feats = build_features(g["demand_mbps"], pd.DatetimeIndex(g["timestamp"]))
            feats = feats.dropna()
            if len(feats) < 30:
                continue

            self.feature_cols = [c for c in feats.columns if c != "demand"]
            split = int(len(feats) * 0.85)
            train, test = feats.iloc[:split], feats.iloc[split:]

            model = GradientBoostingRegressor(**self.model_params)
            model.fit(train[self.feature_cols], train["demand"])
            self.models[beam_id] = model

            if len(test) > 0:
                preds = model.predict(test[self.feature_cols])
                mae = mean_absolute_error(test["demand"], preds)
                rmse = mean_squared_error(test["demand"], preds) ** 0.5

                # naive seasonal baseline: value 24 steps ago
                baseline = test["lag_24"].fillna(test["demand"].mean())
                base_mae = mean_absolute_error(test["demand"], baseline)

                self.metrics[beam_id] = {
                    "mae": mae,
                    "rmse": rmse,
                    "baseline_mae": base_mae,
                    "improvement_pct": 100 * (base_mae - mae) / max(base_mae, 1e-6),
                }
        return self.metrics

    def predict_next(
        self, history: pd.DataFrame, beam_id: str, steps: int, freq_minutes: int = 60
    ) -> pd.DataFrame:
        """
        Recursive multi-step forecast for a single beam.
        Returns df with columns [timestamp, predicted_mbps].
        """
        if beam_id not in self.models:
            raise ValueError(f"No trained model for beam {beam_id}")

        g = history[history["beam_id"] == beam_id].sort_values("timestamp")
        series = list(g["demand_mbps"].values)
        timestamps = list(pd.DatetimeIndex(g["timestamp"]))

        model = self.models[beam_id]
        preds = []
        last_ts = timestamps[-1]

        for _ in range(steps):
            next_ts = last_ts + pd.Timedelta(minutes=freq_minutes)
            tmp = pd.Series(series + [np.nan])
            tmp_ts = pd.DatetimeIndex(timestamps + [next_ts])
            feats = build_features(tmp, tmp_ts)
            row = feats.iloc[[-1]][self.feature_cols]
            row = row.ffill(axis=0).fillna(0)
            yhat = float(model.predict(row)[0])
            yhat = max(yhat, 0.0)

            preds.append({"timestamp": next_ts, "predicted_mbps": yhat})
            series.append(yhat)
            timestamps.append(next_ts)
            last_ts = next_ts

        return pd.DataFrame(preds)

    def predict_all_next(
        self, history: pd.DataFrame, steps: int, freq_minutes: int = 60
    ) -> pd.DataFrame:
        """Forecast all beams and return a long-format DataFrame."""
        frames = []
        for beam_id in self.models:
            f = self.predict_next(history, beam_id, steps, freq_minutes)
            f["beam_id"] = beam_id
            frames.append(f)
        if not frames:
            return pd.DataFrame(columns=["timestamp", "predicted_mbps", "beam_id"])
        return pd.concat(frames, ignore_index=True)