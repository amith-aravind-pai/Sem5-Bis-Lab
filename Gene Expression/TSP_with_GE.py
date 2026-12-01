import numpy as np

# --- GEA Functions --- 
def decode_to_solution(chrom):
    """
    Decodes continuous real-valued genes (float keys) into a valid
    permutation of cities using a Random-Key sorting index representation.
    """
    return np.argsort(chrom)

def run_gene_expression_algorithm(pop_size, no_genes, no_iter, crossover_rate, mutation_rate, random_seed=42):
    """
    Main loop for the Gene-Expression-based Genetic Algorithm.
    """
    np.random.seed(random_seed)

    population = np.random.rand(pop_size, no_genes)
    best_sol = None
    best_fitness = -float('inf')
    history = []

    for i in range(no_iter):

        solutions = [decode_to_solution(chrom) for chrom in population]


        fitness = np.array([evaluate_fitness(sol) for sol in solutions])


        best_idx = np.argmax(fitness)
        if fitness[best_idx] > best_fitness:
            best_fitness = fitness[best_idx]
            best_sol = solutions[best_idx].copy()

        history.append(best_fitness)


        selected_pop = []
        for _ in range(pop_size):
            candidates = np.random.choice(pop_size, size=3, replace=False)
            best_candidate = candidates[np.argmax(fitness[candidates])]
            selected_pop.append(population[best_candidate].copy())

        offspring = []
        for j in range(0, pop_size, 2):
            p1, p2 = selected_pop[j], selected_pop[(j + 1) % pop_size]
            if np.random.rand() < crossover_rate:
                cx_point = np.random.randint(1, no_genes)
                c1 = np.concatenate([p1[:cx_point], p2[cx_point:]])
                c2 = np.concatenate([p2[:cx_point], p1[cx_point:]])
                offspring.extend([c1, c2])
            else:
                offspring.extend([p1, p2])


        for chrom in offspring:
            for gene_idx in range(no_genes):
                if np.random.rand() < mutation_rate:
                    chrom[gene_idx] = np.random.rand()

        population = np.array(offspring)

    return best_sol, best_fitness, history

POP_SIZE = 50
NO_GENES = 15
NO_ITER = 150
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
RANDOM_SEED = 42

print("=== INPUT PARAMETERS ===")
print(f"Population Size:  {POP_SIZE}")
print(f"Number of Genes:  {NO_GENES} (Cities)")
print(f"Iterations:       {NO_ITER}")
print(f"Crossover Rate:   {CROSSOVER_RATE}")
print(f"Mutation Rate:    {MUTATION_RATE}")
print(f"Random Seed:      {RANDOM_SEED}\n")

# Run Algorithm
best_route, best_fit, _ = run_gene_expression_algorithm(
    pop_size=POP_SIZE,
    no_genes=NO_GENES,
    no_iter=NO_ITER,
    crossover_rate=CROSSOVER_RATE,
    mutation_rate=MUTATION_RATE,
    random_seed=RANDOM_SEED
)

# Convert route to native python list of integers
best_route_list = [int(node) for node in best_route]

# Outputs
print("=== OUTPUT RESULTS ===")
print(f"Best Decoded Route Chosen: {best_route_list}")
print(f"Minimum Total Distance:    {-best_fit:.2f}")