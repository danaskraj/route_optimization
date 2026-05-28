from collections import defaultdict
from prophet import Prophet
import pandas as pd
import numpy as np
import logging
import optuna

logging.getLogger("cmdstanpy").disabled = True
logging.getLogger("prophet").setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.ERROR)


class ProphetForecaster:
    def __init__(self):
        self.model = None
        self.brand_last_value = None
        self.brand_pred_value = None

    def _brand_mean_series(self, brand_data):
        date_prices = defaultdict(list)
        for station_data in brand_data.values():
            for date, price in station_data.items():
                date_prices[date].append(float(price))
        return {d: sum(p) / len(p) for d, p in date_prices.items()}

    def fit_brand(self, brand_data):
        mean_series = self._brand_mean_series(brand_data)
        if len(mean_series) < 14:
            raise ValueError("Not enough dates to train and validate Prophet chronologically")

        df = pd.DataFrame(list(mean_series.items()), columns=["ds", "y"])
        df["ds"] = pd.to_datetime(df["ds"])
        df = df.sort_values("ds").reset_index(drop=True)
        train_df = df.iloc[:-7]
        val_df = df.iloc[-7:]

        def objective(trial):
            cp_scale = trial.suggest_float("changepoint_prior_scale", 0.001, 0.5, log=True)
            season_scale = trial.suggest_float("seasonality_prior_scale", 0.01, 10.0, log=True)

            m = Prophet(
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=False,
                changepoint_prior_scale=cp_scale,
                seasonality_prior_scale=season_scale
            )
            m.fit(train_df)
            
            future = m.make_future_dataframe(periods=7)
            forecast = m.predict(future)
            
            preds = forecast["yhat"].iloc[-7:].values
            actuals = val_df["y"].values

            mae = np.mean(np.abs(preds - actuals))

            print(f"[Trial #{trial.number:02d}] CP scale={cp_scale:.4f} | Season scale={season_scale:.2f} -> Validation MAE: {mae:.4f}€")
            return mae

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=12)

        best_params = study.best_params

        self.model = Prophet(
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=False,
            changepoint_prior_scale=best_params["changepoint_prior_scale"],
            seasonality_prior_scale=best_params["seasonality_prior_scale"]
        )
        self.model.fit(df)

        future = self.model.make_future_dataframe(periods=1)
        forecast = self.model.predict(future)
        self.brand_last_value = float(df["y"].iloc[-1])
        self.brand_pred_value = float(forecast["yhat"].iloc[-1])
        return self

    def predict_next_day(self, station_data):
        if self.model is None:
            raise RuntimeError("Call fit_brand() before predict_next_day()")
        if not station_data:
            return None

        df = pd.DataFrame(list(station_data.items()), columns=["ds", "y"])
        df["ds"] = pd.to_datetime(df["ds"])
        df = df.sort_values("ds").reset_index(drop=True)

        last_date = df["ds"].iloc[-1]
        last_value = float(df["y"].iloc[-1])
        tomorrow = last_date + pd.Timedelta(days=1)

        delta = self.brand_pred_value - self.brand_last_value
        predicted = last_value + delta

        return {
            last_date.strftime("%Y-%m-%d"): last_value,
            tomorrow.strftime("%Y-%m-%d"): float(f"{predicted:.3f}"),
        }