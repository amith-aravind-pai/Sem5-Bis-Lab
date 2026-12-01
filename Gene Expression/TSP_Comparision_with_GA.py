import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Generate TSP Instance: 15 Cities
num_cities = 15
cities_coords = np.random.rand(num_cities, 2) * 100

# Distance Matrix
dist_matrix = np.zeros((num_cities, num_cities))
for i in range(num_cities):
    for j in range(num_cities):
        dist_matrix[i, j] = np.linalg.norm(cities_coords[i] - cities_coords[j])

# Fitness: Negative of total path distance
def compute_distance(route):
    dist = 0.0
    for i in range(len(route)):
        dist += dist_matrix[route[i], route[(i + 1) % len(route)]]
    return dist

def evaluate_fitness(route):
    return -compute_distance(route)

def decode_to_solution(chrom):
    # Maps float keys of genes to city permutations (Random Key decoding method)
    return np.argsort(chrom)

def run_gene_expression_algorithm(pop_size, no_genes, no_iter, crossover_rate, mutation_rate):
    np.random.seed(RANDOM_SEED)
    # Initialize float values as chromosomes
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

        # Selection (Tournament Selection)
        selected_pop = []
        for _ in range(pop_size):
            candidates = np.random.choice(pop_size, size=3, replace=False)
            best_candidate = candidates[np.argmax(fitness[candidates])]
            selected_pop.append(population[best_candidate].copy())
        
        # Crossover (Single-Point on Continuous Genomes)
        offspring = []
        for j in range(0, pop_size, 2):
            p1, p2 = selected_pop[j], selected_pop[(j+1)%pop_size]
            if np.random.rand() < crossover_rate:
                cx_point = np.random.randint(1, no_genes)
                c1 = np.concatenate([p1[:cx_point], p2[cx_point:]])
                c2 = np.concatenate([p2[:cx_point], p1[cx_point:]])
                offspring.extend([c1, c2])
            else:
                offspring.extend([p1, p2])

        # Mutation
        for chrom in offspring:
            for gene_idx in range(no_genes):
                if np.random.rand() < mutation_rate:
                    chrom[gene_idx] = np.random.rand()
        
        population = np.array(offspring)

    return best_sol, best_fitness, history

def run_standard_genetic_algorithm(pop_size, num_cities, no_iter, crossover_rate, mutation_rate):
    np.random.seed(RANDOM_SEED)
    # Initialize population as direct random permutations
    population = [np.random.permutation(num_cities) for _ in range(pop_size)]

    best_sol = None
    best_fitness = -float('inf')
    history = []

    for i in range(no_iter):
        fitness = np.array([evaluate_fitness(chrom) for chrom in population])

        best_idx = np.argmax(fitness)
        if fitness[best_idx] > best_fitness:
            best_fitness = fitness[best_idx]
            best_sol = population[best_idx].copy()

        history.append(best_fitness)

        # Selection (Tournament Selection)
        selected_pop = []
        for _ in range(pop_size):
            candidates = np.random.choice(pop_size, size=3, replace=False)
            best_candidate = candidates[np.argmax(fitness[candidates])]
            selected_pop.append(population[best_candidate].copy())

        # Ordered Crossover (OX) for valid permutations
        offspring = []
        for j in range(0, pop_size, 2):
            p1, p2 = selected_pop[j], selected_pop[(j+1)%pop_size]
            if np.random.rand() < crossover_rate:
                cx1, cx2 = sorted(np.random.choice(num_cities, size=2, replace=False))
                # Child 1
                c1 = [None] * num_cities
                c1[cx1:cx2] = p1[cx1:cx2]
                p2_rem = [item for item in p2 if item not in c1]
                c1_idx = cx2
                for item in p2_rem:
                    if c1_idx >= num_cities:
                        c1_idx = 0
                    if c1_idx == cx1:
                        c1_idx = cx2
                    c1[c1_idx] = item
                    c1_idx = (c1_idx + 1) % num_cities
                
                # Child 2
                c2 = [None] * num_cities
                c2[cx1:cx2] = p2[cx1:cx2]
                p1_rem = [item for item in p1 if item not in c2]
                c2_idx = cx2
                for item in p1_rem:
                    if c2_idx >= num_cities:
                        c2_idx = 0
                    if c2_idx == cx1:
                        c2_idx = cx2
                    c2[c2_idx] = item
                    c2_idx = (c2_idx + 1) % num_cities
                
                offspring.extend([np.array(c1), np.array(c2)])
            else:
                offspring.extend([p1, p2])

        # Mutation (Swap Mutation)
        for chrom in offspring:
            if np.random.rand() < mutation_rate:
                idx1, idx2 = np.random.choice(num_cities, size=2, replace=False)
                chrom[idx1], chrom[idx2] = chrom[idx2], chrom[idx1]

        population = offspring

    return best_sol, best_fitness, history

POP_SIZE = 50
NO_GENES = num_cities
NO_ITER = 150
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1

_, gea_best_fit, gea_history = run_gene_expression_algorithm(
    POP_SIZE, NO_GENES, NO_ITER, CROSSOVER_RATE, MUTATION_RATE
)

_, ga_best_fit, ga_history = run_standard_genetic_algorithm(
    POP_SIZE, NO_GENES, NO_ITER, CROSSOVER_RATE, MUTATION_RATE
)

print(f"Gene-Expression Best Distance: {gea_dist_history[-1]:.2f}")
print(f"Standard GA Best Distance:      {ga_dist_history[-1]:.2f}")

# Measure execution time and extract route for Gene-Expression Algorithm
start_time = time.time()
gea_route, gea_fitness, _ = run_gene_expression_algorithm(POP_SIZE, NO_GENES, NO_ITER, CROSSOVER_RATE, MUTATION_RATE)
gea_time = time.time() - start_time

# Measure execution time and extract route for Standard Permutation GA
start_time = time.time()
ga_route, ga_fitness, _ = run_standard_genetic_algorithm(POP_SIZE, num_cities, NO_ITER, CROSSOVER_RATE, MUTATION_RATE)
ga_time = time.time() - start_time

# Convert route arrays to standard Python native int lists
gea_route_list = [int(node) for node in gea_route]
ga_route_list = [int(node) for node in ga_route]

print("=== GENE-EXPRESSION ALGORITHM (GEA) ===")
print(f"Route chosen (city indices): {gea_route_list}")
print(f"Total Distance:              {-gea_fitness:.2f}")
print(f"Execution Time:              {gea_time:.4f} seconds\n")

print("=== STANDARD GENETIC ALGORITHM (GA) ===")
print(f"Route chosen (city indices): {ga_route_list}")
print(f"Total Distance:              {-ga_fitness:.2f}")
print(f"Execution Time:              {ga_time:.4f} seconds")