import os
import pandas as pd

from .finance import FinancialTool


class MacroDataProvider:
    def __init__(self, start_date: str, end_date: str, cache_dir: str = ".cache_macro"):
        self.start_date = start_date
        self.end_date = end_date
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._fin = FinancialTool(start_date, end_date, days=0)
        self._frame = None

    def _cache_path(self, key):
        return os.path.join(
            self.cache_dir, f"{key}_{self.start_date}_{self.end_date}.csv"
        )

    def _load_or_fetch(self, key, fetcher):
        path = self._cache_path(key)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path, index_col=0, parse_dates=[0])
                return df.iloc[:, 0]
            except Exception:
                pass
        result = fetcher()
        if isinstance(result, pd.DataFrame):
            if result.empty:
                return pd.Series(dtype=float, name=key)
            series = result.iloc[:, 0]
        else:
            series = result
        series = series.copy()
        series.name = key
        try:
            series.to_frame(name=key).to_csv(path)
        except Exception:
            pass
        return series

    def get_brent(self):
        return self._load_or_fetch("brent", self._fin.get_brent_oil_price)

    def get_wti(self):
        return self._load_or_fetch("wti", self._fin.get_wti_oil_price)

    def get_eurusd(self):
        return self._load_or_fetch("eurusd", self._fin.get_eurusd)

    def get_all(self) -> pd.DataFrame:
        if self._frame is not None:
            return self._frame

        series_list = []
        for name, fetch in (
            ("brent", self.get_brent),
            ("wti", self.get_wti),
            ("eurusd", self.get_eurusd),
        ):
            try:
                s = fetch()
                if s is None or len(s) == 0:
                    print(f"  macro: {name} returned no data")
                    continue
                series_list.append(s.rename(name))
            except Exception as e:
                print(f"  macro: {name} fetch failed: {e}")

        if not series_list:
            self._frame = pd.DataFrame()
            return self._frame

        df = pd.concat(series_list, axis=1).sort_index()
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")]
        target_index = pd.date_range(self.start_date, self.end_date, freq="D")
        df = df.reindex(df.index.union(target_index)).sort_index()
        df = df.ffill().bfill()
        df = df.loc[self.start_date : self.end_date]
        self._frame = df
        return self._frame
