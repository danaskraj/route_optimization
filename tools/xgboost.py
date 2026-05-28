import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

class XGBoostForecaster:
    def __init__(self):
        self.model = None
        self.scaler_price = MinMaxScaler()
        self.window_size = None

    def _prepare_series(self, data):
        df = pd.DataFrame(list(data.items()), columns=["Date", "price"])
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
        df.sort_index(inplace=True)
        df = df.resample("D").interpolate(method="linear")
        df["day_of_week"] = df.index.dayofweek
        return df

    def _make_features(self, df, window):
        prices = df["price"].values.reshape(-1, 1)
        scaled_prices = self.scaler_price.transform(prices).flatten()
        dows = df["day_of_week"].values / 6.0
        X, y = [], []
        for i in range(len(scaled_prices) - window):
            window_prices = scaled_prices[i : i + window]
            window_dows = dows[i : i + window]
            target_dow = dows[i + window]
            features = np.concatenate([window_prices, window_dows, [target_dow]])
            X.append(features)
            y.append(scaled_prices[i + window])
        return np.array(X), np.array(y)

    def fit_brand(self, brand_data):
        all_prices = []
        prepared = {}
        for addr, station_data in brand_data.items():
            if not station_data:
                continue
            df = self._prepare_series(station_data)
            prepared[addr] = df
            all_prices.append(df["price"].values.reshape(-1, 1))

        if not all_prices:
            raise ValueError("No data to train on")

        self.scaler_price.fit(np.vstack(all_prices))

        def objective(trial):
            w = trial.suggest_int("window_style", 3, 14)
            depth = trial.suggest_int("max_depth", 3, 7)
            lr = trial.suggest_float("learning_rate", 0.01, 0.15)
            n_est = trial.suggest_int("n_estimators", 50, 200, step=50)

            X_train_list, y_train_list = [], []
            X_val_list, y_val_list = [], []

            for df in prepared.values():
                if len(df) <= w + 7:
                    continue

                df_train = df.iloc[:-7]
                df_val = df.iloc[-7:]

                X_tr, y_tr = self._make_features(df_train, w)
                X_v, y_v = self._make_features(df_val, w)

                if len(X_tr):
                    X_train_list.append(X_tr)
                    y_train_list.append(y_tr)
                if len(X_v):
                    X_val_list.append(X_v)
                    y_val_list.append(y_v)

            if not X_train_list or not X_val_list:
                return float("inf")

            X_train, y_train = np.vstack(X_train_list), np.concatenate(y_train_list)
            X_val, y_val = np.vstack(X_val_list), np.concatenate(y_val_list)

            model = xgb.XGBRegressor(n_estimators=n_est, max_depth=depth, learning_rate=lr, verbosity=0)
            model.fit(X_train, y_train)

            preds = model.predict(X_val)
            mae = mean_absolute_error(
                self.scaler_price.inverse_transform(y_val.reshape(-1, 1)),
                self.scaler_price.inverse_transform(preds.reshape(-1, 1)),
            )

            print(f"[Trial #{trial.number:02d}] Window size={w:2d} | Depth={depth} | LR={lr:.3f} -> Validation MAE: {mae:.4f}€")
            return mae

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=12)

        best_params = study.best_params

        self.window_size = best_params["window_style"]
        X_final, y_final = [], []
        for df in prepared.values():
            if len(df) <= self.window_size:
                continue
            X, y = self._make_features(df, self.window_size)
            if len(X):
                X_final.append(X)
                y_final.append(y)

        self.model = xgb.XGBRegressor(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            learning_rate=best_params["learning_rate"],
            verbosity=0
        )
        self.model.fit(np.vstack(X_final), np.concatenate(y_final))
        return study.best_value
    
    def predict_next_day(self, data):
        if self.model is None or self.window_size is None:
            raise RuntimeError("Call fit_brand() before predict_next_day()")
        if len(data) < self.window_size:
            return None

        df = self._prepare_series(data)
        prices = df["price"].values.reshape(-1, 1)
        scaled_prices = self.scaler_price.transform(prices).flatten()
        dows = df["day_of_week"].values / 6.0

        last_window_prices = scaled_prices[-self.window_size :]
        last_window_dows = dows[-self.window_size :]
        last_date = df.index[-1]
        tomorrow = last_date + pd.Timedelta(days=1)
        target_dow = tomorrow.dayofweek / 6.0

        features = np.concatenate(
            [last_window_prices, last_window_dows, [target_dow]]
        ).reshape(1, -1)
        pred_scaled = self.model.predict(features)
        price = self.scaler_price.inverse_transform(pred_scaled.reshape(-1, 1))[0][0]

        return {
            last_date.strftime("%Y-%m-%d"): float(df["price"].iloc[-1]),
            tomorrow.strftime("%Y-%m-%d"): float(f"{price:.3f}"),
        }