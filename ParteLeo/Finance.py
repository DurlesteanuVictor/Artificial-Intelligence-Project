from statistics import fmean, covariance


from functools import reduce
from pandas import DataFrame
from math import sqrt, isfinite


from settings import settings
from evolutie_diferentiala import evolutie_diferentiala


def differential_rate(x: float, y: float) ->  float:
    return (x - y) / y

def cumulative(rates: list[float]):
    return reduce(lambda acc, rate: acc * (rate + 1), rates, 1.0) - 1

def mean(rates: list[float]):
    return sum(rates) / len(rates)

def load_data(histories: dict[str, DataFrame]) -> tuple[dict, dict]:
    data = {}
    indicators = {}
    for symbol, history in histories.items():

        previous_close = None
        scores = []

        for date, close in history['Close'].items():

            date_key = date.date().isoformat()

            if previous_close is not None:
                if date_key not in data:
                    data[date_key] = {}
                score = differential_rate(close, previous_close)
                data[date_key][symbol] = score
                scores.append(score)

            previous_close = close

        indicators[symbol] = {
            "cumulative": cumulative(scores),
            "mean": mean(scores)
        }

    return dict(sorted(data.items())), indicators

def group_returns_by_symbol(finance_data: dict[str, dict[str, float]], symbols: list[str]) -> dict[str, list[float]]:
    if not symbols:
        raise ValueError("At least one ticker is required.")

    returns = {}
    for symbol in symbols:
        returns[symbol] = []

    for day in finance_data.values():
        day_is_valid = True

        for symbol in symbols:
            if symbol not in day or not isfinite(day[symbol]):
                day_is_valid = False
                break

        if day_is_valid:
            for symbol in symbols:
                returns[symbol].append(day[symbol])

    if len(returns[symbols[0]]) < 2:
        raise ValueError("At least two common daily returns are required.")

    return returns


def calculate_mean_returns(returns: dict[str, list[float]]) -> dict[str, float]:
    means = {}

    for symbol, daily_returns in returns.items():
        means[symbol] = fmean(daily_returns)

    return means


def calculate_covariance(returns: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    matrix = {}

    for symbol_a, returns_a in returns.items():
        matrix[symbol_a] = {}

        for symbol_b, returns_b in returns.items():
            matrix[symbol_a][symbol_b] = covariance(returns_a, returns_b)

    return matrix


class Finance:

    def __init__(self, risk_limit):
        self.risk_limit = risk_limit
        self.symbols = list(settings.tickers)

        self._finance_data, self._finance_statistics = load_data(
            settings.get_tickers_history
        )

        returns = group_returns_by_symbol(self._finance_data, self.symbols)
        self.mean_returns = calculate_mean_returns(returns)
        self.covariance = calculate_covariance(returns)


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
            expected_return += weight * self.mean_returns[symbol]

        # print(f"Mean returns: {self.mean_returns}")
        # print(expected_return)

        variance = 0.0
        for a, weight_a in weights.items():
            for b, weight_b in weights.items():
                variance += weight_a * weight_b * self.covariance[a][b]

        risk = sqrt(max(variance, 0.0))

        if risk <= self.risk_limit:
            return expected_return

        excess_risk = risk - self.risk_limit
        return min(self.mean_returns.values()) - excess_risk


if __name__ == "__main__":
    buget = settings.budget  # USD
    fin = Finance(risk_limit=settings.risk_limit)  # 10% volatilitate zilnică

    # O genă pentru fiecare companie, în ordinea din fin.symbols.
    limite = [(0.0, 1.0)] * len(fin.symbols)

    # Transmitem metoda fin.fitness. Algoritmul o apelează pentru fiecare cromozom.
    cromozom, scor = evolutie_diferentiala(
        fitness=fin.fitness,
        limite=limite,
        nr_indivizi=settings.population,
        nr_generatii=settings.generation,
        F=settings.mutation_amp_fact,
        CR=settings.crossover_rate,
        seed=settings.seed,
    )

    # Aplicăm aceeași transformare folosită de fitness pentru a obține
    # ponderile efective ale celui mai bun cromozom găsit.
    ponderi = fin.portfolio_weights(cromozom)

    varianta = 0.0
    for simbol_a, pondere_a in ponderi.items():
        for simbol_b, pondere_b in ponderi.items():
            varianta += pondere_a * pondere_b * fin.covariance[simbol_a][simbol_b]

    risc_zilnic = sqrt(max(varianta, 0.0))

    print(f"Fitness: {scor:.8f}")
    print(f"Volatilitate zilnică estimată: {risc_zilnic:.2%}")
    print(f"Limită de risc zilnică:        {fin.risk_limit:.2%}")

    if risc_zilnic <= fin.risk_limit:
        # Pentru un portofoliu admis, fitness-ul este randamentul mediu zilnic.
        print(f"Randament mediu zilnic estimat: {scor:.4%}")
        print(f"Câștig mediu zilnic estimat la acest buget: {buget * scor:.2f} USD")

        print(f"\nDistribuția bugetului de {buget:,.2f} USD")
        print(f"{'Simbol':<8} {'Pondere':>10} {'Sumă (USD)':>14}")

        for simbol, pondere in ponderi.items():
            suma = buget * pondere
            print(f"{simbol:<8} {pondere:>10.2%} {suma:>14,.2f}")
    else:
        print("În această rulare, algoritmul nu a găsit o alocare sub limita de risc.")
        print("Fitness-ul afișat este scorul penalizat.")