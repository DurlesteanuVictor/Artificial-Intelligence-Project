from collections.abc import Callable, Sequence
from random import Random

def evolutie_diferentiala(
    fitness: Callable[[list[float]], float],
    limite: Sequence[tuple[float, float]],
    nr_indivizi: int,
    nr_generatii: int,
    F: float = 0.8,
    CR: float = 0.9,
    seed: int | None = None,
) -> tuple[list[float], float]:

    rng = Random(seed)
    nr_gene = len(limite)

    populatie = []
    for _ in range(nr_indivizi):
        individ = [rng.uniform(inf, sup) for inf, sup in limite]
        populatie.append((individ, fitness(individ)))

    for _ in range(nr_generatii):
        populatie_noua = []

        for i, (individ, scor) in enumerate(populatie):
            alti_indivizi = [j for j in range(nr_indivizi) if j != i]
            r1, r2, r3 = rng.sample(alti_indivizi, 3)
            x1 = populatie[r1][0]
            x2 = populatie[r2][0]
            baza = populatie[r3][0]

            candidat = individ.copy()
            gena_obligatorie = rng.randrange(nr_gene)
            for j in range(nr_gene):
                if j == gena_obligatorie or rng.random() < CR:
                    candidat[j] = baza[j] + F * (x1[j] - x2[j])

            scor_candidat = fitness(candidat)
            if scor_candidat >= scor:
                populatie_noua.append((candidat, scor_candidat))
            else:
                populatie_noua.append((individ, scor))
        populatie = populatie_noua

    return max(populatie, key=lambda pereche: pereche[1])
