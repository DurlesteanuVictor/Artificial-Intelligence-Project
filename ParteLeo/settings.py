from datetime import datetime
import yfinance as yf
from pandas import DataFrame
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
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

    model_config = SettingsConfigDict(env_file='.env')

    _tickers_history: dict[str, DataFrame] = {}

    @model_validator(mode='after')
    def validate_yfinance_tickers(self):
        for symbol in self.tickers:
            history = yf.Ticker(symbol).history(
                start=self.start_date.date().isoformat(),
                end=self.end_date.date().isoformat(),
                interval="1d",
                auto_adjust=True,
            )
            if history.empty:
                raise ValueError(f"No historical data available for {symbol}")
            self._tickers_history[symbol] = history
        return self

    @property
    def get_tickers_history(self) -> dict[str, DataFrame]:
        return self._tickers_history

settings = Settings()
# print(settings.start_date.date().isoformat())
# print(settings.end_date.date().isoformat())
# print(type(settings.start_date.date().isoformat()))
