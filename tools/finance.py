import pandas as pd
import yfinance as yf
import datetime
import warnings
import os
import requests
import io
from datetime import datetime


class FinancialTool:
    def __init__(self, start_date: str, end_date: str, days: int):
        self.start_date = start_date
        self.end_date = end_date
        self.days = days
        pd.set_option("future.no_silent_downcasting", True)
        warnings.filterwarnings("ignore", category=FutureWarning)

    def _get_yfinance_data(self, tickers: str) -> pd.DataFrame:
        return yf.download(
            tickers=tickers,
            start=self.start_date,
            end=self.end_date,
            progress=False,
        )["Close"]

    @staticmethod
    def _get_data_from_url(url):
        response = requests.get(
            url,
            timeout=15,
        )
        response.raise_for_status()

        return response.content

    def get_brent_oil_price(self, tickers: str = "BZ=F") -> pd.DataFrame:
        return self._get_yfinance_data(tickers=tickers)

    def get_wti_oil_price(self, tickers: str = "CL=F") -> pd.DataFrame:
        return self._get_yfinance_data(tickers=tickers)

    def get_eurusd(self) -> pd.DataFrame:
        return self._get_yfinance_data(tickers="EURUSD=X")

    def get_carbon_permits(self) -> pd.DataFrame:
        return self._get_yfinance_data(tickers="CFI2Zc1")

    def get_fuel_price(self, country: str = "LT") -> pd.DataFrame:
        content = self._get_data_from_url(
            "https://energy.ec.europa.eu/document/download/906e60ca-8b6a-44e7-8589-652854d2fd3f_en?filename=Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx"
        )

        with io.BytesIO(content) as f:
            df = pd.read_excel(f, sheet_name="Prices wo taxes")
        fuel_prices = df[
            [
                "Consumer prices of petroleum products net of duties and taxes",
                f"{country}_price_wo_tax_diesel",
                f"{country}_price_wo_tax_euro95",
            ]
        ].dropna()
        fuel_prices = fuel_prices.iloc[2:].reset_index(drop=True)
        fuel_prices.columns = [
            "Date",
            f"diesel",
            f"gas",
        ]
        fuel_prices = fuel_prices.set_index("Date").sort_index()
        fuel_prices = fuel_prices.loc[datetime.strptime(self.start_date, "%Y-%m-%d") : datetime.strptime(self.end_date, "%Y-%m-%d")]
        return fuel_prices

    def get_gpr(self) -> pd.DataFrame:
        content = self._get_data_from_url(
            "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
        )
        with io.BytesIO(content) as f:
            df = pd.read_excel(f, sheet_name="Sheet1")

        gpr = df[["date", "GPRD_MA7"]].dropna()
        gpr.set_index("date", inplace=True)
        gpr = gpr.loc[datetime.strptime(self.start_date, "%Y-%m-%d") : datetime.strptime(self.end_date, "%Y-%m-%d")]
        return gpr
