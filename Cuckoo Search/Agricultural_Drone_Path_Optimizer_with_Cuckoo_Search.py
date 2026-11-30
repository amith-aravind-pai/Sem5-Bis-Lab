import math
import numpy as np

FIELD_MIN, FIELD_MAX = 0.0, 100.0
START = np.array([0.0, 0.0])      
GOAL = np.array([100.0, 100.0])    

OBSTACLES = [
    (30.0, 35.0, 12.0),   
    (60.0, 55.0, 15.0),  
    (75.0, 25.0, 10.0),   
]

NUM_WAYPOINTS = 4                
no_nests = 25                   
dim = NUM_WAYPOINTS * 2         
pa = 0.25                     
alpha = 1.5                       
beta = 1.5                        
no_iter = 150                      


def cuckoo_search():
    nests = initialize_population(no_nests, dim)
    fitness = [evaluate_fitness(nest) for nest in nests]

    best_sol = None
    best_fitness = -math.inf

    for i in range(no_iter):
        for j in range(no_nests):
            new_sol = levy_flight(nests[j])
            new_fitness = evaluate_fitness(new_sol)

            rand_idx = np.random.randint(0, no_nests)
            if new_fitness > fitness[rand_idx]:
                nests[rand_idx] = new_sol
                fitness[rand_idx] = new_fitness

        nests, fitness = abandon_worst_nests(nests, fitness, pa)

        curr_sol, curr_fitness = get_best(nests, fitness)
        if best_sol is None or curr_fitness > best_fitness:
            best_sol = curr_sol.copy()
            best_fitness = curr_fitness

    return best_sol, best_fitness


def initialize_population(n, d):
    return [np.random.uniform(FIELD_MIN, FIELD_MAX, size=d) for _ in range(n)]


def clip_to_bounds(sol):
    return np.clip(sol, FIELD_MIN, FIELD_MAX)


def generate_levy_step(d):
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))
    sigma_u = (num / den) ** (1 / beta)

    u = np.random.normal(0, sigma_u, size=d)
    v = np.random.normal(0, 1.0, size=d)
    return u / (np.abs(v) ** (1 / beta))


def levy_flight(nest):
    step = generate_levy_step(len(nest))
    new_sol = nest + alpha * step
    return clip_to_bounds(new_sol)


def biased_random_walk(nests):
    idx1, idx2 = np.random.choice(len(nests), size=2, replace=False)
    r = np.random.rand()
    new_sol = nests[idx1] + r * (nests[idx1] - nests[idx2])
    return clip_to_bounds(new_sol)


def sort_by_fitness(nests, fitness):
    paired = sorted(zip(fitness, nests), key=lambda pair: pair[0])
    sorted_fitness = [pair[0] for pair in paired]
    sorted_nests = [pair[1] for pair in paired]
    return sorted_nests, sorted_fitness


def abandon_worst_nests(nests, fitness, pa):
    nests, fitness = sort_by_fitness(nests, fitness)
    cutoff = int(pa * len(nests))

    for k in range(cutoff):
        nests[k] = biased_random_walk(nests)
        fitness[k] = evaluate_fitness(nests[k])

    return nests, fitness


def get_best(nests, fitness):
    best_idx = int(np.argmax(fitness))
    return nests[best_idx], fitness[best_idx]


def segment_obstacle_penalty(p1, p2):
    penalty = 0.0
    seg = p2 - p1
    seg_len_sq = np.dot(seg, seg)

    for cx, cy, radius in OBSTACLES:
        center = np.array([cx, cy])
        if seg_len_sq == 0:
            closest = p1
        else:
            t = np.clip(np.dot(center - p1, seg) / seg_len_sq, 0.0, 1.0)
            closest = p1 + t * seg

        dist = np.linalg.norm(center - closest)
        if dist < radius:
            penalty += 1000.0 + 50.0 * (radius - dist)

    return penalty


def evaluate_fitness(nest):
    waypoints = nest.reshape(NUM_WAYPOINTS, 2)
    path = np.vstack([START, waypoints, GOAL])

    total_distance = 0.0
    obstacle_penalty = 0.0
    turn_penalty = 0.0

    for i in range(len(path) - 1):
        p1, p2 = path[i], path[i + 1]
        total_distance += np.linalg.norm(p2 - p1)
        obstacle_penalty += segment_obstacle_penalty(p1, p2)

        if i > 0:
            v1 = path[i] - path[i - 1]
            v2 = p2 - p1
            norm_prod = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
            cos_theta = np.dot(v1, v2) / norm_prod
            turn_penalty += (1.0 - cos_theta) * 5.0

    total_cost = total_distance + obstacle_penalty + turn_penalty
    return 1.0 / (1.0 + total_cost)


if __name__ == "__main__":
    np.random.seed(42)
    optimal_nest, optimal_fitness = cuckoo_search()
    waypoints = optimal_nest.reshape(NUM_WAYPOINTS, 2)
    full_path = np.vstack([START, waypoints, GOAL])

    print(f"Best Fitness: {optimal_fitness:.6f}")
    print("Optimized Drone Waypoints (x, y):")
    for step_idx, pt in enumerate(full_path):
        print(f"  Point {step_idx}: ({pt[0]:.2f}, {pt[1]:.2f})")