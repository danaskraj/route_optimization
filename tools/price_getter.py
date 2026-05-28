import pandas as pd
import requests
import io
from playwright.sync_api import sync_playwright
import os


COL_DATE = 0
COL_BRAND = 1
COL_LOC = 3
COL_PRICE = 5

class PriceGetter:
    def __init__(self) -> None:
        self.brand_dfs = {}
        self.fuel_station_brands = None

    @staticmethod
    def _clean_name(brand) -> str:
        return "".join(c for c in str(brand) if c.isalnum() or c in (" ", "_")).strip()

    def _load_existing_dates(self) -> dict:
        existing = {}
        if not os.path.exists("results"):
            return existing
        for fname in os.listdir("results"):
            if not fname.endswith(".csv"):
                continue
            try:
                df = pd.read_csv(
                    os.path.join("results", fname), encoding="utf-8-sig", nrows=0
                )
                existing[fname[:-4]] = set(df.columns) - {"location"}
            except Exception:
                pass
        return existing

    def get_prices(self):
        existing_dates = self._load_existing_dates()

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(base_url="https://www.ena.lt/", no_viewport=True)
            page.goto("/dk-visa-informacija")
            page.locator("a").filter(has_text="informacija apie degalų kainas").click()

            rows = page.locator("tbody").first.locator("a").filter(has_text="Kainos").all()

            for row in rows:
                url = row.get_attribute("href").split("?")[0] + "?download=1"
                response = requests.get(url)

                if response.status_code == 200:
                    df = pd.read_excel(io.BytesIO(response.content))

                    df.columns = range(len(df.columns))
                    df = df.iloc[8:].reset_index(drop=True)

                    if self.fuel_station_brands is None:
                        self.fuel_station_brands = [b for b in df[COL_BRAND].unique() if pd.notna(b)]

                    for brand in self.fuel_station_brands:
                        mask = (
                            df[COL_BRAND]
                            .astype(str)
                            .str.contains(str(brand), case=False, na=False, regex=False)
                        )

                        filtered_df = df[mask][[COL_DATE, COL_LOC, COL_PRICE]].copy()
                        filtered_df.columns = ["date", "location", "price"]
                        filtered_df["date"] = filtered_df["date"].astype(str).str.strip()

                        known = existing_dates.get(self._clean_name(brand), set())
                        if known:
                            filtered_df = filtered_df[~filtered_df["date"].isin(known)]

                        if not filtered_df.empty:
                            if brand not in self.brand_dfs:
                                self.brand_dfs[brand] = filtered_df
                            else:
                                self.brand_dfs[brand] = pd.concat(
                                    [self.brand_dfs[brand], filtered_df], ignore_index=True
                                )

    def save_prices(self):
        os.makedirs("results", exist_ok=True)

        for brand, data in self.brand_dfs.items():
            if data.empty:
                continue

            data["date"] = data["date"].astype(str).str.strip()
            data["price"] = pd.to_numeric(data["price"], errors="coerce")

            filepath = f"results/{self._clean_name(brand)}.csv"

            try:
                new_pivot = data.pivot_table(
                    index="location", columns="date", values="price", aggfunc="first"
                ).reset_index()

                if os.path.exists(filepath):
                    existing = pd.read_csv(filepath, encoding="utf-8-sig")
                    new_cols = [c for c in new_pivot.columns if c not in existing.columns]
                    if not new_cols:
                        continue
                    new_pivot = new_pivot[["location"] + new_cols]
                    merged = existing.merge(new_pivot, on="location", how="outer")
                    merged.to_csv(filepath, index=False, encoding="utf-8-sig")
                else:
                    new_pivot.to_csv(filepath, index=False, encoding="utf-8-sig")

            except Exception as e:
                print(f"Error pivoting {brand}: {e}")

    def get_and_save_fuel_prices(self):
        self.get_prices()
        self.save_prices()
