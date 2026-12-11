from math import sqrt

from settings import settings
from finance import Finance
from evolutie_diferentiala import evolutie_diferentiala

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