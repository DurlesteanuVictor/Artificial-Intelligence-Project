from random import Random 
from math import cos, pi, prod, sqrt
from abc import ABC, abstractmethod
from collections.abc import Sequence

class IBenchmark(ABC):
    def __init__(self):
        self._limits: Sequence[tuple[float, float]] = ()

    @property
    def optimal_fitness(self) -> float:
        return 0.0

    @property
    def get_limits(self) -> Sequence[tuple[float, float]]:
        return self._limits
    
        

class IProblem(ABC):

    @abstractmethod
    def get_chromosome_size(self) -> int:
        pass

    @abstractmethod
    def generate_gene(self, exclude, rng):
        pass

    @abstractmethod
    def get_fitness(self, chromosome):
        pass

    @abstractmethod
    def valid_chromosome(self, chromosome) -> bool:
        pass


class Rastrigin(IProblem, IBenchmark):

    def __init__(self, chromosome_size):
        self._chromosome_size = chromosome_size
        self._limits = ((-5.12, 5.12),)

    def get_chromosome_size(self):
        return self._chromosome_size

    def generate_gene(self, exclude: float | None, rng: Random) -> float:
        gene = round(rng.uniform(*self._limits[0]), 2)
        while gene == exclude:
            gene = round(rng.uniform(*self._limits[0]), 2)
        return gene

    def get_fitness(self, chromosome: list) -> float:
        n = len(chromosome)
        return -(10 * n + sum(map(lambda gene: gene**2 - 10 * cos(2*pi*gene), chromosome)))

    def valid_chromosome(self, chromosome: list) -> bool:
        lower, upper = self._limits[0]
        for gene in chromosome:
            if gene < lower or gene > upper:
                return False
        return True


class Sphere(IProblem, IBenchmark):

    def __init__(self, chromosome_size):
        self._chromosome_size = chromosome_size
        self._limits = ((-100, 100),)

    def get_chromosome_size(self):
        return self._chromosome_size

    def generate_gene(self, exclude: float | None, rng: Random) -> float:
        gene = round(rng.uniform(*self._limits[0]), 2)
        while gene == exclude:
            gene = round(rng.uniform(*self._limits[0]), 2)
        return gene

    def get_fitness(self, chromosome: list) -> float:
        return -sum(chr**2 for chr in chromosome)

    def valid_chromosome(self, chromosome: list) -> bool:
        lower, upper = self._limits[0]
        for gene in chromosome:
            if gene < lower or gene > upper:
                return False
        return True



class Grienwank(IProblem, IBenchmark):

    def __init__(self, chromosome_size):
        self._chromosome_size = chromosome_size
        self._limits = ((-32000, 32000),)

    def get_chromosome_size(self):
        return self._chromosome_size

    def generate_gene(self, exclude: float | None, rng: Random) -> float:
        gene = round(rng.uniform(*self._limits[0]), 2)
        while gene == exclude:
            gene = round(rng.uniform(*self._limits[0]), 2)
        return gene

    def get_fitness(self, chromosome: list) -> float:
        return -(1 + (1/4000) * sum(chr**2 for chr in chromosome) - prod(cos(chr/sqrt(index)) for index, chr in enumerate(chromosome, start=1)))

    def valid_chromosome(self, chromosome: list) -> bool:
        lower, upper = self._limits[0]
        for gene in chromosome:
            if gene < lower or gene > upper:
                return False
        return True


# Testing
ras = Rastrigin(3)
spehere = Sphere(3)
grienwank = Grienwank(3)

chromos = [
    [0, 0, 0], [1, 0, 1], [1, 1, -1], [2, 3, 5.11], [0.5, 0.5, -1]
]

for chr in chromos:
    print(ras.get_fitness(chr))
    print(spehere.get_fitness(chr))
    print(grienwank.get_fitness(chr))
    print('-' * 66)