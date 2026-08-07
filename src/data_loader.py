"""Pull daily OHLCV bars for a ticker and cache them locally."""

import os
import shutil
from pathlib import Path

import certifi

# The project lives under a non-ASCII path ("Рабочий стол"), which breaks
# curl_cffi's (yfinance's HTTP backend) handling of the cert bundle path.
# Work around it by pointing at a copy on an ASCII-only path.
_ascii_cert = Path(os.environ["TEMP"]) / "cacert.pem"
if not _ascii_cert.exists():
    shutil.copy(certifi.where(), _ascii_cert)
os.environ["CURL_CA_BUNDLE"] = str(_ascii_cert)
os.environ["SSL_CERT_FILE"] = str(_ascii_cert)

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_daily(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Return a DataFrame of daily bars for `ticker`, using a local CSV cache if present."""
    cache_path = DATA_DIR / f"{ticker}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True)
    df.columns = df.columns.get_level_values(0) if isinstance(df.columns, pd.MultiIndex) else df.columns
    df.to_csv(cache_path)
    return df


if __name__ == "__main__":
    spy = load_daily("SPY")
    print(spy.shape)
    print(spy.head())
    print(spy.tail())
