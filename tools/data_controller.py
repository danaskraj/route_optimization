import pandas as pd
import os
import glob


class DataController:
    def __init__(self, filename="fuel_prices.csv", results_dir="results"):
        self.filename = filename
        self.results_dir = results_dir

    def update_fuel_prices_csv(self, data_lists, filename=None):
        if not filename:
            filename = self.filename
        flat_data = [item for sublist in data_lists for item in sublist]
        new_df = pd.DataFrame(flat_data)
        if not {"date", "address", "price"}.issubset(new_df.columns):
            raise ValueError(
                "Dictionaries must contain 'date', 'address', and 'price' keys"
            )
        if os.path.exists(filename):
            existing_df = pd.read_csv(filename, index_col="address")
            existing_df.columns.name = "date"
            existing_long = existing_df.stack().reset_index(name="price")
            combined_df = pd.concat([existing_long, new_df])
        else:
            combined_df = new_df
        combined_df = combined_df.drop_duplicates(
            subset=["address", "date"], keep="last"
        )
        final_df = combined_df.pivot(index="address", columns="date", values="price")
        try:
            final_df = final_df.reindex(
                sorted(final_df.columns, key=pd.to_datetime), axis=1
            )
        except Exception as e:
            final_df = final_df.sort_index(axis=1)

        final_df.to_csv(filename)

    def get_prices_by_address(self, address, filename=None):
        if not filename:
            filename = self.filename
        try:
            df = pd.read_csv(filename, index_col="address")
        except FileNotFoundError:
            return "Error: File not found."

        matches = df[df.index.str.contains(address, case=False, na=False)]

        if matches.empty:
            return f"No stations found containing: '{address}'"

        for station_name, row in matches.iterrows():
            clean_prices = row.dropna().to_dict()

        return clean_prices

    def get_all_prices(self, filename=None):
        if not filename:
            filename = self.filename
        try:
            df = pd.read_csv(filename, index_col="address")
        except FileNotFoundError:
            return "Error: File not found."

        prices = dict()
        for station_name, row in df.iterrows():
            for side in ["(Vilnius-Kaunas)", "(Kaunas-Vilnius)"]:
                if side in station_name:
                    station_name = str(station_name).replace(f"{side}, ", "")
            clean_prices = row.dropna().to_dict()
            prices[station_name] = clean_prices

        return prices

    def get_brands(self, results_dir=None):
        if not results_dir:
            results_dir = self.results_dir
        files = glob.glob(os.path.join(results_dir, "*.csv"))
        return sorted(os.path.splitext(os.path.basename(f))[0] for f in files)

    def _normalize_dates(self, columns):
        normalized = []
        for col in columns:
            try:
                normalized.append(pd.to_datetime(str(col).strip()))
            except Exception:
                normalized.append(None)
        return normalized

    def get_brand_data(self, brand, results_dir=None):
        """Return {address: {date_str: price}} for one brand CSV file."""
        if not results_dir:
            results_dir = self.results_dir
        path = os.path.join(results_dir, f"{brand}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Brand file not found: {path}")

        df = pd.read_csv(path)
        loc_col = df.columns[0]
        df = df.rename(columns={loc_col: "address"}).set_index("address")

        date_cols = self._normalize_dates(df.columns)
        keep = [(c, d) for c, d in zip(df.columns, date_cols) if d is not None]
        df = df[[c for c, _ in keep]]
        df.columns = [d.strftime("%Y-%m-%d") for _, d in keep]
        df = df.reindex(sorted(df.columns), axis=1)

        result = {}
        for address, row in df.iterrows():
            clean = row.dropna()
            if clean.empty:
                continue
            result[str(address)] = {date: float(price) for date, price in clean.items()}
        return result

    def get_brand_addresses(self, brand, results_dir=None):
        return list(self.get_brand_data(brand, results_dir=results_dir).keys())
