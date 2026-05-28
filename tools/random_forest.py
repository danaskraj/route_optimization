import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

class RandomForestForecaster:
    def __init__(self):
        self.model = None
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
        prices = df["price"].values
        dows = df["day_of_week"].values
        X, y = [], []
        for i in range(len(prices) - window):
            window_prices = prices[i : i + window]
            target_dow = dows[i + window]
            X.append(np.concatenate([window_prices, [target_dow]]))
            y.append(prices[i + window])
        return np.array(X), np.array(y)

    def fit_brand(self, brand_data):
        prepared = {addr: self._prepare_series(v) for addr, v in brand_data.items() if v}
        if not prepared:
            raise ValueError("No data to train on")

        def objective(trial):
            w = trial.suggest_int("window_size", 3, 14)
            n_est = trial.suggest_int("n_estimators", 50, 200, step=50)
            max_depth = trial.suggest_int("max_depth", 3, 10)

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

            model = RandomForestRegressor(
                n_estimators=n_est, 
                max_depth=max_depth, 
                random_state=42, 
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            mae = mean_absolute_error(y_val, preds)

            print(f"[Trial #{trial.number:02d}] Window size={w:2d} | Trees={n_est:3d} | Depth={max_depth:2d} -> Validation MAE: {mae:.4f}€")
            return mae

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=12)

        best_params = study.best_params

        self.window_size = best_params["window_size"]
        X_final, y_final = [], []
        for df in prepared.values():
            if len(df) <= self.window_size:
                continue
            X, y = self._make_features(df, self.window_size)
            if len(X):
                X_final.append(X)
                y_final.append(y)

        self.model = RandomForestRegressor(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(np.vstack(X_final), np.concatenate(y_final))
        return self
    
    def predict_next_day(self, data):
        if self.model is None or self.window_size is None:
            raise RuntimeError("Call fit_brand() before predict_next_day()")
        if len(data) < self.window_size:
            return None

        df = self._prepare_series(data)
        last_window = df["price"].values[-self.window_size :]
        last_date = df.index[-1]
        tomorrow = last_date + pd.Timedelta(days=1)
        features = np.concatenate([last_window, [tomorrow.dayofweek]]).reshape(1, -1)
        pred = self.model.predict(features)[0]

        return {
            last_date.strftime("%Y-%m-%d"): float(df["price"].iloc[-1]),
            tomorrow.strftime("%Y-%m-%d"): float(f"{pred:.3f}"),
        }