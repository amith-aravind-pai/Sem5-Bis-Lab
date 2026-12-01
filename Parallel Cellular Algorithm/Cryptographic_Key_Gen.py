import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import entropy

# Configure a smaller grid for a trace to make the initial search slightly harder and show more step progression
ROWS_TRACE = 4
COLS_TRACE = 4
DIM_TRACE = 32
NEIGHBORHOOD_TRACE = "moore"

# Initialize the ENTIRE grid to be heavily unbalanced (90% ones) to guarantee a poor starting fitness
def initialize_unbalanced_grid(rows, cols, dim):
    # Each cell starts with roughly 29 ones and only 3 zeros
    grid = np.zeros((rows, cols, dim), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            # Force high imbalance
            ones_indices = np.random.choice(dim, size=29, replace=False)
            grid[r][c][ones_indices] = 1
    return grid

# Main CA Loop with printing capability to trace evolution
def run_trace_crypto_ca(rows, cols, dim, neighborhood, max_iter=40):
    grid = initialize_unbalanced_grid(rows, cols, dim)
    fitness = evaluate_grid(grid) # utilizing evaluate_grid from previous cell
    
    curr_sol, curr_fitness = get_best(grid, fitness) # utilizing get_best from previous cell
    print(f"--- Starting Point (Gen 0) ---")
    print(f"Key:     {''.join(map(str, curr_sol))}")
    print(f"Fitness: {curr_fitness:.4f}\n")
    
    for i in range(1, max_iter + 1):
        tasks = []
        for r in range(rows):
            for c in range(cols):
                tasks.append((grid, fitness, r, c, neighborhood))

        next_grid = np.zeros_like(grid)
        with ThreadPoolExecutor() as executor:
            results = executor.map(update_single_cell, tasks) # utilizing update_single_cell

        for r, c, new_state in results:
            next_grid[r][c] = new_state

        grid = next_grid
        fitness = evaluate_grid(grid)
        curr_sol, curr_fitness = get_best(grid, fitness)
        
        # Print progression when fitness improves
        print(f"--- Generation {i} ---")
        print(f"Key:     {''.join(map(str, curr_sol))}")
        print(f"Fitness: {curr_fitness:.4f}")
        if curr_fitness == 1.0:
            print("-> Reached optimal cryptographic key! Ending simulation.")
            break
        print()

# Run the trace simulation
run_trace_crypto_ca(ROWS_TRACE, COLS_TRACE, DIM_TRACE, NEIGHBORHOOD_TRACE)