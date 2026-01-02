from pathlib import Path

import pandas as pd
import yfinance as yf


def construct_filepath(ticker, data_dir, interval) -> Path:
    file_name = f"{ticker}_{interval}.pkl"
    file_path = Path(f"{data_dir}/{file_name}")
    return file_path


def check_existing_data(file_path) -> bool:
    if file_path.exists():
        return True
    else:
        return False


def get_data(ticker, interval, period, lookback) -> pd.DataFrame:
    df = yf.download(tickers=ticker, auto_adjust=True, interval=interval, period=period)
    if df is None or df.empty:
        raise ValueError(f"Failed to download data for ticker {ticker} . ")
    df.columns = df.columns.get_level_values(0)
    df = df.reset_index()

    return df.iloc[-lookback:, :]


def save_data(df, file_path) -> None:
    if check_existing_data(file_path):
        if input("Ok to overwrite existing data? ") in [
            "y",
            "Y",
            "Yes",
            "YES",
            "yes",
            "true",
            "TRUE",
            "True",
        ]:
            df.to_pickle(file_path)
            print(f"Saved data to {file_path} . ")
        else:
            print("File already exists and will not be overwritten. ")
    else:
        df.to_pickle(file_path)
        print(f"Saved data to {file_path} . ")
