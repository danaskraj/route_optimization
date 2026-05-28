import argparse
import os
import sys
import time
from datetime import datetime
from collections import defaultdict
from tools.route_finder import RouteFinder
from tools.price_getter import PriceGetter
import logging
import optuna
import warnings

warnings.filterwarnings("ignore", message="divide by zero encountered in reciprocal")
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import re

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from tools.data_controller import DataController
from tools.macro_data import MacroDataProvider


def _load_prophet():
    from tools.prophet import ProphetForecaster
    return ProphetForecaster


def _load_arima():
    from tools.arima import ARIMAForecaster
    return ARIMAForecaster


def _load_rf():
    from tools.random_forest import RandomForestForecaster
    return RandomForestForecaster


def _load_xgb():
    from tools.xgboost import XGBoostForecaster
    return XGBoostForecaster


def _load_macro():
    from tools.macro_predictor import MacroPredictor
    return MacroPredictor


MODEL_SPECS = [
    ("Prophet", _load_prophet, False),
    ("ARIMA", _load_arima, False),
    ("RandomForest", _load_rf, False),
    ("XGBoost", _load_xgb, False),
    ("MacroPredictor", _load_macro, True),
]

_TOKEN_STOPWORDS = {
    "g", "gatve", "gatvė", "str", "st", "ave", "pr", "lt", "lietuva", "the",
}


def _tokenize(text):
    text = (text or "").lower()
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return {t for t in text.split() if len(t) >= 2 and t not in _TOKEN_STOPWORDS}

def find_brand_match(osm_brand, csv_brands):
    osm = (osm_brand or "").lower().strip()
    if not osm or osm == "generic":
        return None
    for b in csv_brands:
        if b.lower() == osm:
            return b
    candidates = []
    for b in csv_brands:
        bl = b.lower()
        if bl in osm or osm in bl:
            candidates.append((b, abs(len(bl) - len(osm))))
    if candidates:
        candidates.sort(key=lambda x: x[1])
        return candidates[0][0]
    osm_tokens = _tokenize(osm)
    best, best_score = None, 0
    for b in csv_brands:
        score = len(osm_tokens & _tokenize(b))
        if score > best_score:
            best, best_score = b, score
    return best if best_score > 0 else None

def find_address_match(osm_address, csv_addresses, min_overlap=2):
    osm_tokens = _tokenize(osm_address)
    if not osm_tokens:
        return None
    best, best_score = None, 0
    for csv_addr in csv_addresses:
        score = len(osm_tokens & _tokenize(csv_addr))
        if score > best_score:
            best, best_score = csv_addr, score
    return best if best_score >= min_overlap else None

def collect_route_stations(start, end, results_dir, radius, sampling_rate):
    rf = RouteFinder()
    rf.calculate_route_data(start, end)
    print(
        f"  distance: {rf.route_distance:.1f} km   duration: {rf.route_duration:.2f} h"
    )

    osm_stations = rf.get_gas_stations_along_route_segment(
        rf.coordinate_list, radius_meters=radius, sampling_rate=sampling_rate
    )

    dc = DataController(results_dir=results_dir)
    csv_brands = dc.get_brands()
    brand_cache = {}

    route_data = defaultdict(dict)
    today_rows = []
    seen_pairs = set()
    unmatched = 0

    for st in osm_stations:
        brand_match = find_brand_match(st.get("name"), csv_brands)
        if not brand_match:
            unmatched += 1
            continue
        if brand_match not in brand_cache:
            brand_cache[brand_match] = dc.get_brand_data(brand_match)
        brand_data = brand_cache[brand_match]

        addr_match = find_address_match(st.get("address", ""), brand_data.keys())
        if not addr_match:
            unmatched += 1
            continue
        if (brand_match, addr_match) in seen_pairs:
            continue
        seen_pairs.add((brand_match, addr_match))

        prices = brand_data.get(addr_match)
        if not prices:
            continue

        route_data[brand_match][addr_match] = prices
        last_date = max(prices.keys(), key=lambda d: pd.to_datetime(d))
        today_rows.append(
            {
                "brand": brand_match,
                "address": addr_match,
                "date": last_date,
                "price": float(prices[last_date]),
            }
        )

    return dict(route_data), today_rows


def route_fuel_series(route_data) -> pd.Series:
    rows = []
    for brand_data in route_data.values():
        for station_data in brand_data.values():
            for date, price in station_data.items():
                rows.append((date, float(price)))
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=["date", "price"])
    df["date"] = pd.to_datetime(df["date"])
    return df.groupby("date")["price"].mean().sort_index()


def best_macro_lag(fuel: pd.Series, macro: pd.Series, max_lag: int = 10):
    fuel = fuel.copy()
    fuel.index = pd.to_datetime(fuel.index)
    fuel = fuel.sort_index()
    if fuel.empty or macro.empty:
        return 0, float("nan"), 0

    effective_max = min(max_lag, max(0, len(fuel) - 5))
    best_lag, best_corr, best_n = 0, float("nan"), 0
    for k in range(0, effective_max + 1):
        shifted = macro.shift(k)
        joined = pd.concat([fuel.rename("fuel"), shifted.rename("m")], axis=1, sort=False).dropna()
        if len(joined) < 5:
            continue
        if joined["m"].std() == 0 or joined["fuel"].std() == 0:
            continue
        corr = joined["fuel"].corr(joined["m"])
        if pd.isna(corr):
            continue
        if pd.isna(best_corr) or abs(corr) > abs(best_corr):
            best_lag, best_corr, best_n = k, float(corr), len(joined)
    return best_lag, best_corr, best_n


def macro_lag_summary(route_data, macro_df, max_lag=10):
    fuel = route_fuel_series(route_data)
    summary = {}
    if fuel.empty or macro_df is None or macro_df.empty:
        for col in macro_df.columns if macro_df is not None else []:
            summary[col] = {"best_lag_days": None, "influence_pct": None, "n": 0}
        return summary

    for col in macro_df.columns:
        lag, corr, n = best_macro_lag(fuel, macro_df[col], max_lag=max_lag)
        summary[col] = {
            "best_lag_days": lag,
            "influence_pct": (corr * 100.0) if pd.notna(corr) else None,
            "n": n,
        }
    return summary


def truncate_last_observation(brand_data):
    truncated, holdout = {}, {}
    for addr, prices in brand_data.items():
        if not prices:
            continue
        if len(prices) < 5:
            truncated[addr] = dict(prices)
            continue
        last_date = max(prices.keys(), key=lambda d: pd.to_datetime(d))
        holdout[addr] = float(prices[last_date])
        truncated[addr] = {d: p for d, p in prices.items() if d != last_date}
    return truncated, holdout


def _last_two(pred):
    items = list(pred.items())
    return items[0][0], items[0][1], items[-1][0], items[-1][1]


def _make_model(factory, macro_df, needs_macro, lag):
    if needs_macro:
        return factory(macro_df=macro_df, lag=lag)
    return factory()


def run_model(
    model_name, factory, route_data, full_brand_map, macro_df, needs_macro, lag
):
    fit_seconds = 0.0
    predict_seconds = 0.0
    abs_errors, signed_errors, percent_errors = [], [], []
    pred_dirs, actual_dirs = [], []
    tomorrow = {}
    n_attempted = 0

    for brand, route_stations in route_data.items():
        full_data = full_brand_map.get(brand)
        if not full_data:
            continue

        truncated, holdout = truncate_last_observation(full_data)
        if holdout and any(len(v) >= 3 for v in truncated.values()):
            try:
                t0 = time.perf_counter()
                back = _make_model(factory, macro_df, needs_macro, lag)
                back.fit_brand(truncated)
                fit_seconds += time.perf_counter() - t0
            except Exception as e:
                back = None
            if back is not None:
                for addr in route_stations:
                    actual = holdout.get(addr)
                    station_data = truncated.get(addr)
                    if actual is None or not station_data or len(station_data) < 3:
                        continue
                    try:
                        t0 = time.perf_counter()
                        pred = back.predict_next_day(station_data)
                        predict_seconds += time.perf_counter() - t0
                    except Exception:
                        continue
                    if not pred:
                        continue
                    _, last_price, _, predicted = _last_two(pred)
                    err = predicted - actual
                    abs_errors.append(abs(err))
                    signed_errors.append(err)
                    if actual:
                        percent_errors.append(abs(err) / abs(actual))
                    p_dir = (predicted > last_price) - (predicted < last_price)
                    a_dir = (actual > last_price) - (actual < last_price)
                    pred_dirs.append(p_dir)
                    actual_dirs.append(a_dir)

        try:
            t0 = time.perf_counter()
            prod = _make_model(factory, macro_df, needs_macro, lag)
            prod.fit_brand(full_data)
            fit_seconds += time.perf_counter() - t0
        except Exception as e:
            continue

        for addr in route_stations:
            station_data = full_data.get(addr)
            if not station_data:
                continue
            n_attempted += 1
            try:
                t0 = time.perf_counter()
                pred = prod.predict_next_day(station_data)
                predict_seconds += time.perf_counter() - t0
            except Exception:
                continue
            if not pred:
                continue
            tom_date, tom_price = list(pred.items())[-1]
            tomorrow[(brand, addr)] = {"date": tom_date, "price": float(tom_price)}

    n = len(abs_errors)
    return {
        "n": n,
        "n_attempted": n_attempted,
        "mae": (sum(abs_errors) / n) if n else None,
        "rmse": ((sum(e * e for e in signed_errors) / len(signed_errors)) ** 0.5)
        if signed_errors
        else None,
        "max_ae": max(abs_errors) if abs_errors else None,
        "bias": (sum(signed_errors) / len(signed_errors)) if signed_errors else None,
        "mape_pct": (100.0 * sum(percent_errors) / len(percent_errors))
        if percent_errors
        else None,
        "dir_acc_pct": (
            100.0
            * sum(1 for p, a in zip(pred_dirs, actual_dirs) if p == a)
            / len(pred_dirs)
        )
        if pred_dirs
        else None,
        "hit_2c_pct": (
            100.0 * sum(1 for e in abs_errors if e <= 0.02) / len(abs_errors)
        )
        if abs_errors
        else None,
        "hit_5c_pct": (
            100.0 * sum(1 for e in abs_errors if e <= 0.05) / len(abs_errors)
        )
        if abs_errors
        else None,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "total_seconds": fit_seconds + predict_seconds,
        "tomorrow": tomorrow,
    }


def build_row(model_name, stats, cheapest_today, route_id, args, timestamp, macro_summary):
    cheapest_tomorrow = None
    for (brand, addr), info in stats["tomorrow"].items():
        if cheapest_tomorrow is None or info["price"] < cheapest_tomorrow["price"]:
            cheapest_tomorrow = {
                "brand": brand,
                "address": addr,
                "date": info["date"],
                "price": info["price"],
            }

    savings = (
        round(abs(cheapest_today["price"] - cheapest_tomorrow["price"]), 3)
        if (cheapest_today is not None and cheapest_tomorrow is not None)
        else None
    )

    row = {
        "route_id": route_id,
        "model": model_name,
        "timestamp": timestamp,
        "start": args.start,
        "end": args.end,
        "today_cheapest_brand": cheapest_today["brand"],
        "today_cheapest_address": cheapest_today["address"],
        "today_cheapest_date": cheapest_today["date"],
        "today_cheapest_price": cheapest_today["price"],
        "tomorrow_cheapest_brand": cheapest_tomorrow["brand"] if cheapest_tomorrow else None,
        "tomorrow_cheapest_address": cheapest_tomorrow["address"] if cheapest_tomorrow else None,
        "tomorrow_cheapest_date": cheapest_tomorrow["date"] if cheapest_tomorrow else None,
        "tomorrow_cheapest_price": cheapest_tomorrow["price"] if cheapest_tomorrow else None,
        "predicted_savings": savings,
        "backtest_n": stats["n"],
        "mae": stats["mae"],
        "rmse": stats["rmse"],
        "max_ae": stats["max_ae"],
        "bias": stats["bias"],
        "mape_pct": stats["mape_pct"],
        "directional_accuracy_pct": stats["dir_acc_pct"],
        "hit_within_2c_pct": stats["hit_2c_pct"],
        "hit_within_5c_pct": stats["hit_5c_pct"],
        "fit_seconds": stats["fit_seconds"],
        "predict_seconds": stats["predict_seconds"],
        "total_seconds": stats["total_seconds"],
        "n_stations_predicted": len(stats["tomorrow"]),
        "n_stations_attempted": stats["n_attempted"],
    }

    for col in ("brent", "wti", "eurusd"):
        info = (macro_summary or {}).get(col, {})
        row[f"{col}_best_lag_days"] = info.get("best_lag_days")
        row[f"{col}_influence_pct"] = info.get("influence_pct")
        row[f"{col}_lag_n"] = info.get("n")

    return row


def append_csv(rows, output_path):
    new_df = pd.DataFrame(rows)
    if not os.path.exists(output_path):
        new_df.to_csv(output_path, index=False, encoding="utf-8")
        return "created"
    existing = pd.read_csv(output_path)
    if list(existing.columns) == list(new_df.columns):
        new_df.to_csv(output_path, mode="a", header=False, index=False, encoding="utf-8")
        return "appended"
    combined = pd.concat([existing, new_df], ignore_index=True, sort=False)
    combined.to_csv(output_path, index=False, encoding="utf-8")
    return "appended (schema migrated)"


def main():
    print(f"\n=== Getting fuel prices ===")
    price_getter = PriceGetter()
    price_getter.get_and_save_fuel_prices()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="Vilnius")
    parser.add_argument("--end", default="Kaunas")
    parser.add_argument("--output", default="route_predictions.csv")
    parser.add_argument("--lag", type=int, default=5, help="MacroPredictor lag")
    parser.add_argument(
        "--max-lag",
        type=int,
        default=10,
        help="Largest lag (days) to scan when measuring macro influence",
    )
    parser.add_argument("--history-days", type=int, default=365)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[m for m, _, _ in MODEL_SPECS],
        help="Subset of models (default: all)",
    )

    args = parser.parse_args()
    print("\n=== Getting route ===")
    route_data, today_rows = collect_route_stations(
        args.start, args.end, "results", 1000, None
    )
    if not today_rows:
        print("No matched stations along route. Exiting.")
        return

    today_rows.sort(key=lambda r: r["price"])
    cheapest_today = today_rows[0]

    all_dates = []
    for brand_data in route_data.values():
        for station in brand_data.values():
            all_dates.extend(station.keys())
    dates = pd.to_datetime(all_dates)
    fuel_min, fuel_max = dates.min(), dates.max()
    macro_start = (fuel_min - pd.Timedelta(days=args.history_days)).strftime("%Y-%m-%d")
    macro_end = fuel_max.strftime("%Y-%m-%d")
    
    macro_df = MacroDataProvider(macro_start, macro_end).get_all()
    if macro_df.empty:
        macro_df = None
    dc = DataController(results_dir="results")
    full_brand_map = {b: dc.get_brand_data(b) for b in route_data.keys()}

    macro_summary = (
        macro_lag_summary(route_data, macro_df, max_lag=args.max_lag)
        if macro_df is not None
        else {}
    )
    selected = set(args.models) if args.models else None
    route_id = f"{args.start} - {args.end}"
    timestamp = datetime.now().isoformat(timespec="seconds")

    rows = []
    for model_name, loader, needs_macro in MODEL_SPECS:
        if selected is not None and model_name not in selected:
            continue
        if needs_macro and macro_df is None:
            print(f"\n[{model_name}] skipped (no macro data)")
            continue
        try:
            factory = loader()
        except ImportError as e:
            print(f"\n[{model_name}] unavailable: {e}")
            continue

        print(f"\n=== Running {model_name} ===")
        stats = run_model(
            model_name, factory, route_data, full_brand_map, macro_df, needs_macro, args.lag
        )
        mae_str = "n/a" if stats["mae"] is None else f"{stats['mae']:.4f}€"
        print(
            f"  fit={stats['fit_seconds']:.2f}s   predict={stats['predict_seconds']:.2f}s"
            f"   MAE={mae_str}   stations predicted={len(stats['tomorrow'])}"
        )
        rows.append(
            build_row(
                model_name, stats, cheapest_today, route_id, args, timestamp, macro_summary
            )
        )

    if not rows:
        print("\nNo model produced predictions; nothing to write.")
        return

    append_csv(rows, args.output)

    best_gas_station = {"mae": 1.0, "todays_price": 0, "tomorrows_price": 0, "todays_address": "", "tomorrows_address": "", "model": ""}
    for r in rows:
        if r.get("mae") is not None and r["mae"] < best_gas_station["mae"]:
            best_gas_station["mae"] = r["mae"]
            best_gas_station["todays_price"] = r["today_cheapest_price"]
            best_gas_station["todays_address"] = r["today_cheapest_address"]
            best_gas_station["tomorrows_address"] = r["tomorrow_cheapest_address"]
            best_gas_station["tomorrows_price"] = r["tomorrow_cheapest_price"]
            best_gas_station["model"] = r["model"]

    print("\nBest model:", best_gas_station["model"], "MAE:", best_gas_station["mae"])
    print("Todays price:", best_gas_station["todays_price"])
    print("Tomorrows price:", best_gas_station["tomorrows_price"])
    if best_gas_station["todays_price"] < best_gas_station["tomorrows_price"]:
        print("Fill up today")
        gas_station_address = {best_gas_station["todays_address"]}
    else:
        print("Fill up tomorrow")
        gas_station_address = {best_gas_station["tomorrows_address"]}
    print(f"Optimized route: https://www.google.com/maps/dir/{args.start}/{list(gas_station_address)[0].replace(" ", "+")}/{args.end}")


if __name__ == "__main__":
    main()
