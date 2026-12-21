from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import yfinance as yf

from pandas import DataFrame
from pydantic import PrivateAttr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DATA_DIRECTORY = Path(__file__).resolve().parent / "data"


def fetch_history(tickers: list[str], start_date: str, end_date: str) -> DataFrame:
    """
        Function responsible for fetching and parsing history data for given tickers using yfinance py module.
        Parsing method: fetched data will be indexed and sorted by date, while the columns are represented by their symbol name
    """
    histories = {}

    for symbol in tickers:
        history = yf.Ticker(symbol).history(
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=True,
        )

        if history.empty or history["Close"].dropna().empty:
            raise ValueError(f"No historical data available for {symbol}")

        prices = history["Close"].copy()
        prices.index = prices.index.strftime("%Y-%m-%d")

        histories[symbol] = prices

    return DataFrame(histories).sort_index()


def save_history(history: DataFrame, filepath: Path):
    """ Function responsible for Saving tickers history in the form of a .csv file """

    with NamedTemporaryFile(mode="w", dir=filepath.parent, delete=False, encoding="utf-8", newline="") as file:
        temporary_path = Path(file.name)
    try:
        history.to_csv(temporary_path, index_label="Date")
        temporary_path.replace(filepath)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_history(tickers: list[str], start_date: str, end_date: str) -> DataFrame:
    """
        Function responsible in retrieving stock data based on given parameters.
        If data is already fetched and persisted -> then load local data.
            * New ticker's histories that are not arleady fetched, will be fetched and joined within the local data file.
        If data is not present -> then fetch data and persist within a local file in the 'data' package.
    """

    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    filename = f"{start_date}_{end_date}.csv"
    filepath = DATA_DIRECTORY / filename

    if filepath.exists():

        history = pd.read_csv(filepath, index_col="Date")
        missing_tickers = []
        for symbol in tickers:
            if symbol not in history.columns:
                missing_tickers.append(symbol)
        if missing_tickers:
            missing_history = fetch_history(missing_tickers, start_date, end_date)
            history = history.join(missing_history, how="outer")
            history = history.sort_index()
            save_history(history, filepath)
    else:
        history = fetch_history(tickers, start_date, end_date)
        save_history(history, filepath)

    return history[tickers]


def calculate_returns(history: DataFrame) -> dict:
    """ Function responsible for parsing the history DataFrame into a structured dict """
    data = {}

    daily_returns = history.pct_change(fill_method=None)
    daily_returns = daily_returns.dropna()

    for symbol in daily_returns.columns:
        data[symbol] = daily_returns[symbol].tolist()

    return data


class Settings(BaseSettings):
    """ Class responsible for loading, parsing and validating environment data. """
    start_date: datetime
    end_date: datetime
    tickers: list[str]

    budget: float
    risk_limit: float

    population: int
    generation: int
    mutation_amp_fact: float
    crossover_rate: float
    seed: int
    chromosome_size: int

    model_config = SettingsConfigDict(env_file='.env')

    _tickers_history: dict = PrivateAttr(
        default_factory=dict
    )

    """ This decorated function will fetch, parse and validate parameter given data """
    @model_validator(mode='after')
    def resolve_yfinance_tickers(self):
        history = load_history(
            self.tickers,
            self.start_date.date().isoformat(),
            self.end_date.date().isoformat()
        )

        self._tickers_history = calculate_returns(history)

        return self

    @property
    def get_tickers_history(self) -> dict:
        return self._tickers_history

settings = Settings()
