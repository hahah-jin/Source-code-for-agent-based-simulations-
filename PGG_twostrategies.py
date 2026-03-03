import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from joblib import Parallel, delayed
import time

import matplotlib
matplotlib.use('TkAgg')

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from joblib import Parallel, delayed
import time


@njit(nogil=True)
def comb_nb(n, k):
    if k < 0 or k > n: return 0.0
    if k == 0 or k == n: return 1.0
    if k > n // 2: k = n - k
    res = 1.0
    for i in range(k):
        res = res * (n - i) / (i + 1)
    return res


@njit(nogil=True)
def get_r_linear(jC, n, r1, rn):
    #if jC == 0: return 0.0
    #return r1 + (jC - 1) / (n - 1) * (rn - r1)
    return r1 + (rn - r1) / ( np.exp( (jC / n-1)))
     # if jC > n-2:
     #     return rn
     # else:
     #    return r1
    #return r1 + (rn-r1)*jC/n
    # return rn

@njit(nogil=True)
def calc_single_state_payoff(Nc, N, n, c, r1, rn):
    denom = comb_nb(N - 1, n - 1)
    if denom == 0: return 0.0, 0.0

    Pi_C_sum = 0.0
    if Nc > 0:
        for k in range(n):
            ways = comb_nb(Nc - 1, k) * comb_nb(N - Nc, n - 1 - k)
            if ways > 0:
                prob = ways / denom
                jC = k + 1
                r = get_r_linear(jC, n, r1, rn)
                Pi_C_sum += prob * ((r * jC * c / n) - c)

    Pi_D_sum = 0.0
    if Nc < N:
        for k in range(n):
            ways = comb_nb(Nc, k) * comb_nb(N - 1 - Nc, n - 1 - k)
            if ways > 0:
                prob = ways / denom
                jC = k
                if jC > 0:
                    r = get_r_linear(jC, n, r1, rn)
                    Pi_D_sum += prob * (r * jC * c / n)
    return Pi_C_sum, Pi_D_sum


@njit(nogil=True)
def precompute_payoff_table(N, n, c, r1, rn):
    table_C = np.zeros(N + 1, dtype=np.float64)
    table_D = np.zeros(N + 1, dtype=np.float64)
    for i in range(N + 1):
        pc, pd = calc_single_state_payoff(i, N, n, c, r1, rn)
        table_C[i] = pc
        table_D[i] = pd
    return table_C, table_D


@njit(nogil=True)
def pgg_naive_lookup_sim(seed, N, n, c, mu, delta, table_C, table_D, steps):
    np.random.seed(seed)


    agents = np.zeros(N, dtype=np.int8)
    for i in range(N // 2): agents[i] = 1

    Nc = N // 2
    total_Nc = 0.0

    for _ in range(steps):

        idx_i = np.random.randint(0, N)
        strat_i = agents[idx_i]


        if np.random.random() < mu:
            new_strat = 1 - strat_i
            agents[idx_i] = new_strat
            if new_strat == 1:
                Nc += 1
            else:
                Nc -= 1
        else:

            idx_j = np.random.randint(0, N)
            strat_j = agents[idx_j]


            Pi_C = table_C[Nc]
            Pi_D = table_D[Nc]

            pi_i = Pi_C if strat_i == 1 else Pi_D
            pi_j = Pi_C if strat_j == 1 else Pi_D

            payoff_diff = pi_j - pi_i


            if -delta * payoff_diff > 100:
                prob = 0.0
            else:
                prob = 1.0 / (1.0 + np.exp(-delta * payoff_diff))

            if np.random.random() < prob:
                if strat_i != strat_j:
                    agents[idx_i] = strat_j
                    if strat_j == 1:
                        Nc += 1
                    else:
                        Nc -= 1

        total_Nc += Nc

    return total_Nc / (steps * N)



def run_task(params):
    return pgg_naive_lookup_sim(*params)


def run_batch(num_avg, N, n, c, mu, delta, r1, rn, steps):

    table_C, table_D = precompute_payoff_table(N, n, c, r1, rn)

    seeds = np.random.randint(0, 10000000, size=num_avg)
    tasks = [(seed, N, n, c, mu, delta, table_C, table_D, steps) for seed in seeds]

    results = Parallel(n_jobs=10, backend="loky")(delayed(run_task)(t) for t in tasks)
    return np.mean(results)


def theoretical_stationary(N, n, c, delta, r1, rn):
    term = (rn * (N - n) / n + 1 - N) * c
    fC = 0.5 + (term / 4.0) * delta
    fC = max(0.0, min(1.0, fC))
    return fC, 1.0 - fC



if __name__ == '__main__':

    N = 100
    n = 5
    c = 1.0
    mu = 0.001
    STEPS = 10 ** 8
    TRIALS = 15

    start_total = time.time()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    #--- x=delta ---
    #
    # deltas = np.logspace(-5, 0, 15)
    # r1_a, rn_a = 3.0, 3.0
    # sim_res_a = []
    # theo_C_a = []
    # theo_D_a = []
    #
    # for i, d in enumerate(deltas):
    #     t0 = time.time()
    #     avg_fc = run_batch(TRIALS, N, n, c, mu, d, r1_a, rn_a, STEPS)
    #     sim_res_a.append(avg_fc)
    #     tc, td = theoretical_stationary(N, n, c, d, r1_a, rn_a)
    #     theo_C_a.append(tc)
    #     theo_D_a.append(td)
    #
    # ax1.semilogx(deltas, sim_res_a, 's', label='Sim (Naive+Lookup)', color='orange')
    # ax1.semilogx(deltas, [1 - x for x in sim_res_a], '^', label='Sim (D)', color='green')
    # ax1.semilogx(deltas, theo_C_a, '-', label='Theory (C)', color='orange', alpha=0.6)
    # ax1.semilogx(deltas, theo_D_a, '-', label='Theory (D)', color='green', alpha=0.6)
    # ax1.set_title('(a) Naive Logic + Lookup Table')
    # ax1.legend()

    # # --- x=r(n)---

    r_ns = np.linspace(2, 8, 13)
    delta_b = 0.01
    r1_b = 2
    sim_res_b = []
    theo_C_b = []
    theo_D_b = []

    for i, r in enumerate(r_ns):
        t0 = time.time()
        avg_fc = run_batch(TRIALS, N, n, c, mu, delta_b, r1_b, r, STEPS)
        sim_res_b.append(avg_fc)
        tc, td = theoretical_stationary(N, n, c, delta_b, r1_b, r)
        theo_C_b.append(tc);
        theo_D_b.append(td)

    threshold = n * (N - 1) / (N - n)
    ax2.axvline(x=threshold, color='gray', linestyle='--')
    ax2.plot(r_ns, sim_res_b, 's', label='Sim (Naive+Lookup)', color='orange')
    ax2.plot(r_ns, [1 - x for x in sim_res_b], 'o', label='Sim (D)', color='green')
    ax2.plot(r_ns, theo_C_b, '-', label='Theory (C)', color='orange', alpha=0.6)
    ax2.plot(r_ns, theo_D_b, '-', label='Theory (D)', color='green', alpha=0.6)
    ax2.set_title('(b) Naive Logic + Lookup Table')
    ax2.legend()


    plt.show()