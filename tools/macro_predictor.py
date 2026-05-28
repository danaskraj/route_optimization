import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from sklearn.metrics import mean_absolute_error

optuna.logging.set_verbosity(optuna.logging.WARNING)

class MacroPredictor:
    def __init__(self, macro_df: pd.DataFrame | None = None, lag: int = 5):
        self.macro_df = macro_df.copy() if macro_df is not None else pd.DataFrame()
        self.lag = lag
        self.model = None
        self.feature_cols = None

    def _macro_columns(self):
        return list(self.macro_df.columns) if not self.macro_df.empty else []

    def _featurize(self, station_data: dict) -> pd.DataFrame:
        df = pd.DataFrame(list(station_data.items()), columns=["date", "price"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        df = df.resample("D").interpolate(method="linear")
        df["day_of_week"] = df.index.dayofweek

        if not self.macro_df.empty:
            df = df.join(self.macro_df, how="left").ffill().bfill()

        for col in ["price"] + self._macro_columns():
            if col not in df.columns:
                continue
            for k in range(1, self.lag + 1):
                df[f"{col}_lag{k}"] = df[col].shift(k)

        return df.dropna()

    def _feature_columns(self, sample_df: pd.DataFrame):
        cols = ["day_of_week"]
        for col in ["price"] + self._macro_columns():
            for k in range(1, self.lag + 1):
                name = f"{col}_lag{k}"
                if name in sample_df.columns:
                    cols.append(name)
        return cols

    def fit_brand(self, brand_data: dict):
        feature_cols = None
        valid_station_data = {}
        
        for addr, station_data in brand_data.items():
            if not station_data or len(station_data) < self.lag + 7:
                continue
                
            featured = self._featurize(station_data)
            if featured.empty:
                continue
                
            if feature_cols is None:
                feature_cols = self._feature_columns(featured)
                
            missing = [c for c in feature_cols if c not in featured.columns]
            if missing:
                continue
                
            valid_station_data[addr] = featured
            
        if not valid_station_data:
            raise ValueError("No data to train on")
            
        self.feature_cols = feature_cols

        def objective(trial):
            depth = trial.suggest_int("max_depth", 3, 7)
            lr = trial.suggest_float("learning_rate", 0.01, 0.15)
            n_est = trial.suggest_int("n_estimators", 50, 300, step=50)
            subsample = trial.suggest_float("subsample", 0.6, 1.0)

            X_train_list, y_train_list = [], []
            X_val_list, y_val_list = [], []

            for featured in valid_station_data.values():
                df_train = featured.iloc[:-7]
                df_val = featured.iloc[-7:]

                if not df_train.empty:
                    X_train_list.append(df_train[self.feature_cols].values)
                    y_train_list.append(df_train["price"].values)
                
                if not df_val.empty:
                    X_val_list.append(df_val[self.feature_cols].values)
                    y_val_list.append(df_val["price"].values)

            if not X_train_list or not X_val_list:
                return float("inf")

            X_train = np.vstack(X_train_list)
            y_train = np.concatenate(y_train_list)
            X_val = np.vstack(X_val_list)
            y_val = np.concatenate(y_val_list)

            model = xgb.XGBRegressor(
                n_estimators=n_est, 
                max_depth=depth, 
                learning_rate=lr,
                subsample=subsample,
                random_state=42,
                verbosity=0
            )
            model.fit(X_train, y_train)
            
            preds = model.predict(X_val)
            mae = mean_absolute_error(y_val, preds)
            
            print(f"[Trial #{trial.number:02d}] Depth={depth} | LR={lr:.3f} | N_est={n_est:.3f} -> Validation MAE: {mae:.4f}€")
            return mae

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=12) 

        best_params = study.best_params

        all_X_final, all_y_final = [], []
        for featured in valid_station_data.values():
            all_X_final.append(featured[self.feature_cols].values)
            all_y_final.append(featured["price"].values)
            
        X_final = np.vstack(all_X_final)
        y_final = np.concatenate(all_y_final)

        self.model = xgb.XGBRegressor(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            learning_rate=best_params["learning_rate"],
            subsample=best_params["subsample"],
            random_state=42,
            verbosity=0
        )
        self.model.fit(X_final, y_final)
        
        return self

    def predict_next_day(self, station_data: dict):
        if self.model is None or self.feature_cols is None:
            raise RuntimeError("Call fit_brand() before predict_next_day()")
        if not station_data or len(station_data) < self.lag + 1:
            return None

        featured = self._featurize(station_data)
        if featured.empty:
            return None

        last_date = featured.index[-1]
        last_price = float(featured["price"].iloc[-1])
        tomorrow = last_date + pd.Timedelta(days=1)

        feat = {"day_of_week": int(tomorrow.dayofweek)}
        for col in ["price"] + self._macro_columns():
            if col not in featured.columns:
                continue
            feat[f"{col}_lag1"] = float(featured[col].iloc[-1])
            for k in range(2, self.lag + 1):
                prev_name = f"{col}_lag{k - 1}"
                if prev_name in featured.columns:
                    feat[f"{col}_lag{k}"] = float(featured[prev_name].iloc[-1])

        try:
            x = np.array([[feat[c] for c in self.feature_cols]])
        except KeyError:
            return None
        pred = float(self.model.predict(x)[0])

        return {
            last_date.strftime("%Y-%m-%d"): last_price,
            tomorrow.strftime("%Y-%m-%d"): float(f"{pred:.3f}"),
        }

    def feature_importance(self):
        if self.model is None or self.feature_cols is None:
            return {}
        importances = self.model.feature_importances_
        return dict(sorted(
            zip(self.feature_cols, map(float, importances)),
            key=lambda kv: kv[1],
            reverse=True,
        ))
