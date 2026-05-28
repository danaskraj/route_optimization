from collections import defaultdict
import pandas as pd
import pmdarima as pm


class ARIMAForecaster:
    def __init__(self):
        self.model = None
        self.brand_last_value = None
        self.brand_pred_value = None

    def _brand_mean_series(self, brand_data):
        date_prices = defaultdict(list)
        for station_data in brand_data.values():
            for date, price in station_data.items():
                date_prices[date].append(float(price))
        items = sorted(date_prices.items(), key=lambda kv: pd.to_datetime(kv[0]))
        return {d: sum(p) / len(p) for d, p in items}

    def fit_brand(self, brand_data):
        mean_series = self._brand_mean_series(brand_data)
        if len(mean_series) < 8:
            raise ValueError("Need at least 8 dates for weekly-seasonal ARIMA")

        df = pd.DataFrame(list(mean_series.items()), columns=["Date", "price"])
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
        df = df.resample("D").interpolate()

        self.model = pm.auto_arima(
            df["price"],
            seasonal=True,
            m=7,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
        )

        prediction = self.model.predict(n_periods=1)
        self.brand_last_value = float(df["price"].iloc[-1])
        self.brand_pred_value = float(prediction.iloc[0])
        return self

    def predict_next_day(self, station_data):
        if self.model is None:
            raise RuntimeError("Call fit_brand() before predict_next_day()")
        if not station_data:
            return None

        df = pd.DataFrame(list(station_data.items()), columns=["Date", "price"])
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)

        last_date = df["Date"].iloc[-1]
        last_value = float(df["price"].iloc[-1])
        tomorrow = last_date + pd.Timedelta(days=1)

        delta = self.brand_pred_value - self.brand_last_value
        predicted = last_value + delta

        return {
            last_date.strftime("%Y-%m-%d"): last_value,
            tomorrow.strftime("%Y-%m-%d"): float(f"{predicted:.3f}"),
        }
