import random

from ga_individual import (copy_schedule, evaluate, nurse_options,
                           random_individual, repair)


def tournament_select(population, fits, rng, k=3):
    """Return the best of `k` randomly drawn individuals."""
    contenders = rng.sample(range(len(population)), min(k, len(population)))
    winner = min(contenders, key=lambda i: fits[i])
    return population[winner]


def crossover(parent_a, parent_b, rng):
    """One-point crossover on the day axis; returns a new schedule."""
    n_days = len(next(iter(parent_a.values())))
    cut = rng.randint(1, n_days - 1)
    return {nurse: parent_a[nurse][:cut] + parent_b[nurse][cut:] for nurse in parent_a}


def mutate(schedule, inst, rng, rate=0.03):
    """Return a mutated copy: each day is mutated with probability `rate`."""
    mutant = copy_schedule(schedule)
    nurses = list(mutant)
    n_days = len(mutant[nurses[0]])

    for d in range(n_days):
        if rng.random() >= rate:
            continue
        kind = rng.choice(("swap", "off", "change"))
        if kind == "swap":
            a, b = rng.sample(nurses, 2)
            cell_a, cell_b = mutant[a][d], mutant[b][d]
            ok_a = cell_b is None or cell_b[1] in inst.nurses[a]["skills"]
            ok_b = cell_a is None or cell_a[1] in inst.nurses[b]["skills"]
            if ok_a and ok_b:
                mutant[a][d], mutant[b][d] = cell_b, cell_a
        elif kind == "off":
            mutant[rng.choice(nurses)][d] = None
        else:
            nurse = rng.choice(nurses)
            mutant[nurse][d] = rng.choice(nurse_options(inst, nurse))
    return mutant


def run_ga(inst, pop_size=50, generations=200, seed=0, improve=None,
           crossover_rate=0.9, mutation_rate=0.02, elite=2, tournament_k=3):
    """Evolve a population and return (best_schedule, history).

    `history[g]` is the best scalar fitness after generation g (never increases, because
    of elitism).  `improve(schedule, inst, rng)` is an optional per-child local search.
    The run is deterministic for a given `seed`.
    """
    rng = random.Random(seed)

    population = [random_individual(inst, rng) for _ in range(pop_size)]
    fits = [evaluate(s, inst) for s in population]

    history = []
    for _ in range(generations):
        order = sorted(range(pop_size), key=lambda i: fits[i])
        next_pop = [copy_schedule(population[i]) for i in order[:elite]]
        next_fits = [fits[i] for i in order[:elite]]

        while len(next_pop) < pop_size:
            parent_a = tournament_select(population, fits, rng, tournament_k)
            parent_b = tournament_select(population, fits, rng, tournament_k)

            if rng.random() < crossover_rate:
                child = crossover(parent_a, parent_b, rng)
            else:
                child = copy_schedule(parent_a)

            child = mutate(child, inst, rng, mutation_rate)
            child = repair(child, inst, rng)
            if improve is not None:
                child = improve(child, inst, rng)

            next_pop.append(child)
            next_fits.append(evaluate(child, inst))

        population, fits = next_pop, next_fits
        history.append(min(fits))

    best_i = min(range(pop_size), key=lambda i: fits[i])
    return population[best_i], history
