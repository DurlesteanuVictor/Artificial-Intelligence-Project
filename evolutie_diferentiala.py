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
    """Întoarce perechea (cel mai bun vector găsit, fitness-ul său).

    Un fitness mai mare este preferat. Fiecare pereche din limite definește
    intervalul de inițializare al unei gene. Mutația poate depăși intervalul.
    Se presupun cel puțin o genă, minimum 4 indivizi, nr_generatii >= 0,
    0 < F <= 2 și 0 <= CR <= 1. Parametrul seed permite repetarea rulării.
    """
    rng = Random(seed)
    nr_gene = len(limite)

    # Inițializare și calculul adaptării pentru fiecare cromozom.
    populatie = []
    for _ in range(nr_indivizi):
        individ = [rng.uniform(inf, sup) for inf, sup in limite]
        populatie.append((individ, fitness(individ)))

    for _ in range(nr_generatii):
        populatie_noua = []

        for i, (individ, scor) in enumerate(populatie):
            # Cei trei donatori sunt distincți și diferiți de individul i.
            alti_indici = [j for j in range(nr_indivizi) if j != i]
            r1, r2, r3 = rng.sample(alti_indici, 3)
            x1 = populatie[r1][0]
            x2 = populatie[r2][0]
            baza = populatie[r3][0]

            # Încrucișare binomială cu cel puțin o genă preluată din mutant.
            candidat = individ.copy()
            gena_obligatorie = rng.randrange(nr_gene)
            for j in range(nr_gene):
                if j == gena_obligatorie or rng.random() < CR:
                    candidat[j] = baza[j] + F * (x1[j] - x2[j])

            # Selecție între candidat și individul din generația curentă.
            scor_candidat = fitness(candidat)
            if scor_candidat >= scor:
                populatie_noua.append((candidat, scor_candidat))
            else:
                populatie_noua.append((individ, scor))

        populatie = populatie_noua

    return max(populatie, key=lambda pereche: pereche[1])
