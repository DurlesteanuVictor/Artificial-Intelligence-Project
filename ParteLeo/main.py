import random
import sys

from math import sqrt

from settings import settings
from finance import Finance
from evolutie_diferentiala import evolutie_diferentiala
from markowitz import Markowitz

def portfolio_metrics(weights, stats):
    expected_return = 0.0
    variance = 0.0

    for symbol, weight in weights.items():
        expected_return += weight * stats[symbol]["mean"]
        for other, other_weight in weights.items():
            variance += weight * other_weight * stats[symbol]["covariance"][other]

    return expected_return, sqrt(max(variance, 0.0))


def print_comparison(weights_de, result_ma, statistics, risk_limit, budget):
    return_de, risk_de = portfolio_metrics(weights_de, statistics)
    return_ma = result_ma.expected_return

    print("\nComparatie intre evolutia diferentiala si Markowitz")
    print(f"{'Metoda':<14}{'Randament mediu/zi':>22}{'Volatilitate/zi':>20}")
    print("-" * 56)
    print(f"{'DE':<14}{return_de:>22.6%}{risk_de:>20.6%}")
    print(f"{'Markowitz':<14}{return_ma:>22.6%}{result_ma.volatility:>20.6%}")
    print("-" * 56)


    overlap = 0.0
    for symbol, weight_de in weights_de.items():
        overlap += min(weight_de, result_ma.weights[symbol])

    overlap = min(1.0, overlap)
    print(f"Suprapunerea alocarilor: {overlap:.4%}")


if __name__ == "__main__":

    budget = settings.budget

    fin = Finance(risk_limit=settings.risk_limit)
    statistics = fin.finance_statistics

    result_ma = Markowitz.from_finance(fin).optimize()
    weights_ma = result_ma.weights
    allocation_ma = result_ma.allocate(budget)

    limits = [(0.0, 1.0)] * len(fin.symbols)
    chromosome, score = evolutie_diferentiala(
        fitness=fin.fitness,
        limite=limits,
        nr_indivizi=settings.population,
        nr_generatii=settings.generation,
        F=settings.mutation_amp_fact,
        CR=settings.crossover_rate,
        seed=random.randint(-sys.maxsize - 1, sys.maxsize),
    )

    evolutionary_weights = fin.portfolio_weights(chromosome)

    cumulative_values = []
    for symbol in fin.symbols:
        cumulative = fin.finance_statistics[symbol]["cumulative"]
        cumulative_values.append(cumulative)
    cumulative_weights = fin.portfolio_weights(cumulative_values)


    print(f"Lista stocurilor: {fin.symbols}")
    print(f"Bugetul folosit: {budget}€")
    print(f"Limita de volatilitate zilnica: {fin.risk_limit * 100}%")
    print(f"CUM = randament cumulativ\nDE = randament prin evolutia diferentiala\nMA = randament prin algoritmul teoretic de optimizare Markowitz")

    header = (
        f"{'Symbol':<10}"
        f"{'Cumulative':>20}"
        f"{'Mean/day':>12}"
        f"{'Weight CUM':>16}"
        f"{'Weight DE':>16}"
        f"{'Weight MA':>16}"
        f"{'CUM (€)':>15}"
        f"{'DE (€)':>15}"
        f"{'MA (€)':>15}"
    )

    separator = "-" * len(header)
    print(header)
    print(separator)

    for symbol in fin.symbols:
        cumulative = statistics[symbol]["cumulative"]
        mean = statistics[symbol]["mean"]

        weight_cum = cumulative_weights[symbol]
        weight_de = evolutionary_weights[symbol]
        weight_ma = weights_ma[symbol]

        amount_cum = budget * weight_cum
        amount_de = budget * weight_de
        amount_ma = allocation_ma[symbol]

        print(
            f"{symbol:<10}"
            f"{cumulative:>20.2%}"
            f"{mean:>12.4%}"
            f"{weight_cum:>16.2%}"
            f"{weight_de:>16.2%}"
            f"{weight_ma:>16.2%}"
            f"{amount_cum:>14,.2f}€"
            f"{amount_de:>14,.2f}€"
            f"{amount_ma:>14,.2f}€"
        )

    print(separator)
    print_comparison(evolutionary_weights, result_ma, statistics, fin.risk_limit, budget)