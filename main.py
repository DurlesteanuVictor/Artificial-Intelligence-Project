from settings import settings
from evolutie_diferentiala import evolutie_diferentiala
from benchmarks import Rastrigin, Sphere, Grienwank


if __name__=="__main__":

    rastrigin = Rastrigin(chromosome_size=settings.chromosome_size)

    sphere = Sphere(chromosome_size=settings.chromosome_size)

    grienwank = Grienwank(chromosome_size=settings.chromosome_size)

    benchmarks = [rastrigin, sphere, grienwank]

    for b in benchmarks:

        evolution = evolutie_diferentiala(
            fitness=b.get_fitness,
            limite=b.get_limits,
            nr_indivizi=settings.population,
            nr_generatii=settings.generation,
            CR=settings.crossover_rate,
            F=settings.mutation_amp_fact,
            seed=None
        )

