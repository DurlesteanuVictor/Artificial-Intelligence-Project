from statistics import fmean, covariance
from functools import reduce
from math import sqrt

from settings import settings

def calculate_covariance(history, current_rates) -> dict:
    covariance_line = {}
    for compared_symbol, compared_rates in history.items():
        covariance_line [compared_symbol] = covariance(current_rates, compared_rates)
    return covariance_line


def calculate_statistic(history: dict):

    statistics = {}
    for symbol, rates in history.items():
        statistics[symbol] = {
            "cumulative": reduce(lambda acc, rate: acc * (1 + rate), rates, 1.0) - 1,
            "mean": fmean(rates),
            "covariance": calculate_covariance(history, rates)
        }

    return statistics



class Finance:

    def __init__(self, risk_limit: float = 0.01):
        self.risk_limit = risk_limit
        self.symbols = list(settings.tickers)

        self._finance_data = settings.get_tickers_history
        self.finance_statistics = calculate_statistic(self._finance_data)

        self._minimum_mean = min(
            stock["mean"] for stock in self.finance_statistics.values()
        )


    def portfolio_weights(self, chromosome: list[float]) -> dict[str, float]:
        weights = {}
        for symbol, gene in zip(self.symbols, chromosome, strict=True):
            weights[symbol] = max(0.0, gene)

        total = sum(weights.values())
        returned = {}

        if total == 0:
            for symbol in weights:
                returned[symbol] = 1.0 / len(weights)
            return returned

        for symbol, value in weights.items():
            returned[symbol] = value / total

        return returned


    def fitness(self, chromosome: list[float]) -> float:
        weights = self.portfolio_weights(chromosome)

        expected_return = 0

        for symbol, weight in weights.items():
            expected_return += weight * self.finance_statistics[symbol]['mean']

        variance = 0.0
        for a, weight_a in weights.items():
            for b, weight_b in weights.items():
                variance += weight_a * weight_b * self.finance_statistics[a]['covariance'][b]

        risk = sqrt(max(variance, 0.0))

        if risk <= self.risk_limit:
            return expected_return

        excess_risk = risk - self.risk_limit
        return self._minimum_mean - excess_risk
