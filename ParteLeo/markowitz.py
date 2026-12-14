
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from scipy.optimize import minimize


@dataclass
class Portfolio:
    weights: dict[str, float]
    expected_return: float
    volatility: float

    def allocate(self, budget: float) -> dict[str, float]:
        """Keep full precision until displaying the amounts."""
        if not isfinite(budget) or budget < 0:
            raise ValueError("Budget must be finite and nonnegative.")
        amounts = {}
        for symbol, weight in self.weights.items():
            amounts[symbol] = weight * budget
        return amounts


def _read_statistics(statistics: dict, symbols: list[str]):
    """Use exactly the same order for means, covariance rows and columns."""
    size = len(symbols)
    if not size or len(set(symbols)) != size:
        raise ValueError("Provide at least one stock and no duplicate symbols.")

    means = np.empty(size)
    covariance = np.empty((size, size))
    for i, symbol in enumerate(symbols):
        stock = statistics[symbol]
        means[i] = stock["mean"]
        for j, other in enumerate(symbols):
            covariance[i, j] = stock["covariance"][other]

    if not np.isfinite(means).all() or not np.isfinite(covariance).all():
        raise ValueError("Means and covariances must be finite.")
    if not np.allclose(covariance, covariance.T, rtol=1e-9, atol=1e-14):
        raise ValueError("The covariance matrix must be symmetric.")
    covariance = (covariance + covariance.T) / 2
    if np.linalg.eigvalsh(covariance).min() < -1e-13:
        raise ValueError("The covariance matrix must be positive semidefinite.")

    return means * 100, covariance * 100**2


class Markowitz:
    """Maximize mean daily return with a cap on daily portfolio volatility."""

    def __init__(self, statistics: dict, risk_limit: float, symbols=None):
        if not isfinite(risk_limit) or risk_limit < 0:
            raise ValueError("Risk limit must be finite and nonnegative.")
        self.risk_limit = risk_limit
        self.symbols = list(statistics if symbols is None else symbols)
        self._means, self._covariance = _read_statistics(statistics, self.symbols)

    @classmethod
    def from_finance(cls, fin):
        """Reuse Finance's statistics, ticker order and limit without fetching data."""
        if hasattr(fin, "finance_statistics"):
            statistics = fin.finance_statistics
        else:
            statistics = fin._finance_statistics
        return cls(statistics, fin.risk_limit, fin.symbols)

    def _variance(self, weights):
        return float(weights @ self._covariance @ weights)

    def _portfolio(self, weights) -> Portfolio:
        result = {}
        for symbol, weight in zip(self.symbols, weights, strict=True):
            result[symbol] = float(weight)
        return Portfolio(
            weights=result,
            expected_return=float(self._means @ weights) / 100,
            volatility=sqrt(max(0.0, self._variance(weights))) / 100,
        )

    def _solve(self, start, objective, gradient, risk_constraint=None):
        constraints = [{
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones_like(w),
        }]
        if risk_constraint is not None:
            constraints.append(risk_constraint)

        solution = minimize(
            objective, start, jac=gradient, method="SLSQP",
            bounds=[(0.0, 1.0)] * len(self.symbols),
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if not solution.success:
            raise RuntimeError(f"Markowitz solver failed: {solution.message}")
        weights = solution.x
        if (not np.isfinite(weights).all() or abs(weights.sum() - 1) > 1e-8
                or weights.min() < -1e-8):
            raise RuntimeError("The solver returned invalid weights.")
        weights = np.maximum(weights, 0.0)
        return weights / weights.sum()

    def optimize(self) -> Portfolio:
        equal = np.full(len(self.symbols), 1.0 / len(self.symbols))
        minimum = self._solve(
            equal, self._variance, lambda w: 2 * self._covariance @ w
        )
        min_risk = self._portfolio(minimum).volatility
        if min_risk > self.risk_limit + 1e-12:
            raise ValueError(
                f"Daily risk limit {self.risk_limit:.6%} is infeasible. "
                f"Minimum daily volatility is {min_risk:.6%}."
            )

        best = np.zeros(len(self.symbols))
        best[np.argmax(self._means)] = 1.0
        if self._portfolio(best).volatility <= self.risk_limit:
            return self._portfolio(best)

        cap = (100 * self.risk_limit) ** 2
        risk_constraint = {
            "type": "ineq",
            "fun": lambda w: cap - self._variance(w),
            "jac": lambda w: -2 * self._covariance @ w,
        }
        weights = self._solve(
            minimum, lambda w: -self._means @ w, lambda w: -self._means,
            risk_constraint,
        )

        if self._variance(weights) > cap + 1e-9:
            raise RuntimeError("The solution exceeds the requested risk limit.")
        target = max(self._variance(minimum), cap * (1 - 1e-12))
        if self._variance(weights) > target:
            low, high = 0.0, 1.0
            for _ in range(55):
                fraction = (low + high) / 2
                trial = minimum + fraction * (weights - minimum)
                if self._variance(trial) <= target:
                    low = fraction
                else:
                    high = fraction
            weights = minimum + low * (weights - minimum)
        return self._portfolio(weights)

