import math
import numpy as np

D_MIN, D_MAX = 0.05, 0.95         
R_LOAD = 45.0                     
DIODE_DROP = 0.7                   

V_OC_STC = 21.6                   
I_SC_STC = 5.0                  
V_MP_STC = 17.5                 
I_MP_STC = 4.58                   

C2 = (V_MP_STC / V_OC_STC - 1.0) / math.log(1.0 - I_MP_STC / I_SC_STC)
C1 = (1.0 - I_MP_STC / I_SC_STC) * math.exp(-V_MP_STC / (C2 * V_OC_STC))

IRRADIANCE_PROFILE = [1000.0, 650.0, 350.0]

no_wolves = 20                 
dim = 1                        
no_iter = 60                     
a = 2.0                           


def grey_wolf_optimizer():
    global a
    wolves = initialize_population(no_wolves, dim)
    fitness = [evaluate_fitness(wolf) for wolf in wolves]

    alpha, beta, delta = get_top_three(wolves, fitness)

    for i in range(no_iter):
        for j in range(no_wolves):
            pos_alpha = encircle_leader(wolves[j], alpha, a)
            pos_beta = encircle_leader(wolves[j], beta, a)
            pos_delta = encircle_leader(wolves[j], delta, a)

            wolves[j] = update_position(pos_alpha, pos_beta, pos_delta)

        a = 2.0 * (1.0 - i / no_iter)
        fitness = [evaluate_fitness(wolf) for wolf in wolves]
        alpha, beta, delta = get_top_three(wolves, fitness)

    return alpha, evaluate_fitness(alpha)


def initialize_population(n, d):
    return [np.random.uniform(D_MIN, D_MAX, size=d) for _ in range(n)]


def clip_to_bounds(sol):
    return np.clip(sol, D_MIN, D_MAX)


def get_top_three(wolves, fitness):
    ranked_indices = np.argsort(fitness)[::-1]
    alpha = wolves[ranked_indices[0]].copy()
    beta = wolves[ranked_indices[1]].copy()
    delta = wolves[ranked_indices[2]].copy()
    return alpha, beta, delta


def encircle_leader(wolf, leader, a_val):
    r1 = np.random.rand(len(wolf))
    r2 = np.random.rand(len(wolf))

    A = 2.0 * a_val * r1 - a_val
    C = 2.0 * r2
    D = np.abs(C * leader - wolf)

    return leader - A * D


def update_position(pos_alpha, pos_beta, pos_delta):
    new_pos = (pos_alpha + pos_beta + pos_delta) / 3.0
    return clip_to_bounds(new_pos)


def pv_string_voltage(current):
    total_voltage = 0.0
    for g in IRRADIANCE_PROFILE:
        g_ratio = g / 1000.0
        i_sc = I_SC_STC * g_ratio
        v_oc = V_OC_STC * (1.0 + 0.05 * math.log(g_ratio))

        if current <= i_sc:
            ratio = max(0.0, 1.0 - current / i_sc)
            v_mod = C2 * v_oc * math.log(1.0 + ratio / C1)
        else:
            v_mod = -DIODE_DROP

        total_voltage += v_mod

    return max(0.0, total_voltage)


def pv_operating_point(duty_cycle):
    r_eq = R_LOAD * ((1.0 - duty_cycle) ** 2)
    max_current = I_SC_STC * (max(IRRADIANCE_PROFILE) / 1000.0)

    low, high = 0.0, max_current
    for _ in range(40):
        mid = 0.5 * (low + high)
        if pv_string_voltage(mid) - mid * r_eq > 0.0:
            low = mid
        else:
            high = mid

    i_op = 0.5 * (low + high)
    v_op = pv_string_voltage(i_op)
    power = v_op * i_op
    return v_op, i_op, power


def evaluate_fitness(wolf):
    duty_cycle = float(wolf[0])
    _, _, power = pv_operating_point(duty_cycle)
    return power


if __name__ == "__main__":
    np.random.seed(42)
    best_wolf, max_power = grey_wolf_optimizer()
    opt_duty = float(best_wolf[0])
    v_mpp, i_mpp, p_mpp = pv_operating_point(opt_duty)

    print(f"Optimal Duty Cycle (d*): {opt_duty:.4f}")
    print(f"GMPP Operating Voltage:  {v_mpp:.2f} V")
    print(f"GMPP Operating Current:  {i_mpp:.2f} A")
    print(f"Global Max Power (GMPP): {p_mpp:.2f} W")