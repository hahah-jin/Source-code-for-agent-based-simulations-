import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from joblib import Parallel, delayed
import time



@njit(nogil=True)
def get_r_linear(jC, jP, n, r1, rn):
    #r_base = 2 #2
    #return r_base + (rn - r_base) * jC / n + (r1 - r_base) * jP / n
    #return r_base + (rn - r_base) * jC / n + (r1 - r_base) * jP / n+50*jC*jP/(n^2)
    #return r1
    return r_base + (rn - r_base) / (np.exp(((jC+jP) / n - 1)))



@njit(nogil=True)
def precompute_local_payoff_table(n, c, r1, rn, beta, gamma):


    table = np.zeros((3, n, n), dtype=np.float64)


    for k in range(n):
        for l in range(n):
            if k + l > n - 1:
                continue

            m = n - 1 - k - l

            r_D = get_r_linear(k, l, n, r1, rn)
            total_contrib_D = (k + l) * c
            table[0, k, l] = (r_D * total_contrib_D / n) - beta * l

            r_C = get_r_linear(k + 1, l, n, r1, rn)
            total_contrib_C = (k + 1 + l) * c
            table[1, k, l] = (r_C * total_contrib_C / n) - c

            r_P = get_r_linear(k, l + 1, n, r1, rn)
            total_contrib_P = (k + l + 1) * c
            table[2, k, l] = (r_P * total_contrib_P / n) - c - gamma * m

    return table


@njit(nogil=True)
def pgg_fast_stochastic_sim(seed, N, n, c, mu, delta, local_table, steps):
    np.random.seed(seed)


    agents = np.zeros(N, dtype=np.int8)
    for i in range(N):
        if i < N // 3:
            agents[i] = 0
        elif i < 2 * N // 3:
            agents[i] = 1
        else:
            agents[i] = 2

    Nc = np.sum(agents == 1)
    Np = np.sum(agents == 2)
    Nd = N - Nc - Np

    total_Nc = 0.0
    total_Np = 0.0

    for _ in range(steps):
        idx_i = np.random.randint(0, N)
        strat_i = agents[idx_i]

        if np.random.random() < mu:
            new_strat = strat_i
            while new_strat == strat_i:
                new_strat = np.random.randint(0, 3)

            if strat_i == 1:
                Nc -= 1
            elif strat_i == 2:
                Np -= 1
            else:
                Nd -= 1

            if new_strat == 1:
                Nc += 1
            elif new_strat == 2:
                Np += 1
            else:
                Nd += 1

            agents[idx_i] = new_strat
            strat_i = new_strat

        else:
            idx_j = np.random.randint(0, N)
            strat_j = agents[idx_j]

            if strat_i != strat_j:


                pool_C = Nc
                pool_P = Np
                if strat_i == 1:
                    pool_C -= 1
                elif strat_i == 2:
                    pool_P -= 1

                pool_total = N - 1
                sample_size = n - 1

                k_i = np.random.hypergeometric(pool_C, pool_total - pool_C, sample_size)
                if sample_size - k_i > 0:
                    l_i = np.random.hypergeometric(pool_P, (pool_total - pool_C) - pool_P, sample_size - k_i)
                else:
                    l_i = 0

                pi_i = local_table[strat_i, k_i, l_i]

                pool_C_j = Nc
                pool_P_j = Np
                if strat_j == 1:
                    pool_C_j -= 1
                elif strat_j == 2:
                    pool_P_j -= 1

                k_j = np.random.hypergeometric(pool_C_j, pool_total - pool_C_j, sample_size)
                if sample_size - k_j > 0:
                    l_j = np.random.hypergeometric(pool_P_j, (pool_total - pool_C_j) - pool_P_j, sample_size - k_j)
                else:
                    l_j = 0

                pi_j = local_table[strat_j, k_j, l_j]

                payoff_diff = pi_j - pi_i
                if -delta * payoff_diff > 100:
                    prob = 0.0
                else:
                    prob = 1.0 / (1.0 + np.exp(-delta * payoff_diff))

                if np.random.random() < prob:
                    if strat_i == 1:
                        Nc -= 1
                    elif strat_i == 2:
                        Np -= 1
                    else:
                        Nd -= 1

                    if strat_j == 1:
                        Nc += 1
                    elif strat_j == 2:
                        Np += 1
                    else:
                        Nd += 1

                    agents[idx_i] = strat_j

        total_Nc += Nc
        total_Np += Np

    return total_Nc / (steps * N), Nd / N, total_Np / (steps * N)


def run_task_fast(params):
    return pgg_fast_stochastic_sim(*params)


def run_batch_fast(num_avg, N, n, c, mu, delta, r1, rn, beta, gamma, steps):
    local_table = precompute_local_payoff_table(n, c, r1, rn, beta, gamma)

    seeds = np.random.randint(0, 10000000, size=num_avg)
    tasks = [(seed, N, n, c, mu, delta, local_table, steps) for seed in seeds]

    results = Parallel(n_jobs=10, backend="loky")(delayed(run_task_fast)(t) for t in tasks)
    res_arr = np.array(results)
    means = np.mean(res_arr, axis=0)
    fC = means[0]
    fP = means[2]
    fD = 1.0 - fC - fP
    return fC, fD, fP


def theoretical_stationary(N, n, c, delta, r1, rn, beta, gamma):
    sum_CD_minus_DC = (r1 * (N - n) / n + 1 - N) * c
    sum_PD_minus_DP = c * (rn * (N - n) / n + 1 - N) + (beta - gamma) * N * (n - 1) / 2
    sum_CP_minus_PC = (N - n) / n * c * (r1 - rn)

    fC = 1.0 / 3.0 + (delta / 9.0) * (sum_CD_minus_DC + sum_CP_minus_PC)
    fP = 1.0 / 3.0 + (delta / 9.0) * (sum_PD_minus_DP - sum_CP_minus_PC)

    fC = max(0.0, min(1.0, fC))
    fP = max(0.0, min(1.0, fP))
    return fC, 1.0 - fC - fP, fP


if __name__ == '__main__':
    N = 100;
    n = 5;
    c = 1.0;
    mu = 0.001
    beta = 0.1;
    gamma = 0.01
    STEPS = 10**8
    TRIALS = 15
    r_base=1.1

    start_total = time.time()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- x=delta ---
    #
    # # deltas = np.logspace(-5, 0.5, 15)
    # deltas =[1e-5, 2.2e-5, 4.7e-5, 1.02e-4, 2.2e-4, 4.77e-4,
    #  1.03e-3, 2.24e-3, 4.84e-3, 1.049e-2, 2.272e-2,
    #  4.921e-2, 1.0658e-1, 2.3085e-1, 5e-1]
    # r1_a, rn_a = 5, 8
    #
    # sim_a, theo_a = [], []
    # total_points_a = len(deltas)
    #
    # for i, d in enumerate(deltas, 1):
    #     t0 = time.time()
    #     res_sim = run_batch_fast(TRIALS, N, n, c, mu, d, r1_a, rn_a, beta, gamma, STEPS)
    #     res_theo = theoretical_stationary(N, n, c, d, r1_a, rn_a, beta, gamma)
    #     sim_a.append(res_sim)
    #     theo_a.append(res_theo)
    #     elapsed = time.time() - t0

    #     progress = f"{i}/{total_points_a}"
    #     print(f"{progress:>6} {d:10.1e} | {res_sim[0]:8.4f} {res_sim[1]:8.4f} {res_sim[2]:8.4f} | "
    #           f"{res_theo[0]:8.4f} {res_theo[1]:8.4f} {res_theo[2]:8.4f} | {elapsed:8.2f}")
    #
    # print("=" * 80)
    # sim_a = np.array(sim_a);
    # theo_a = np.array(theo_a)
    # ax1.semilogx(deltas, sim_a[:, 0], 's', color='blue', label='Sim(C)')
    # ax1.semilogx(deltas, sim_a[:, 1], '^', color='red', label='Sim(D)')
    # ax1.semilogx(deltas, sim_a[:, 2], 'o', color='green', label='Sim(P)')
    # ax1.semilogx(deltas, theo_a[:, 0], '-', color='blue', alpha=0.5)
    # ax1.semilogx(deltas, theo_a[:, 1], '-', color='red', alpha=0.5)
    # ax1.semilogx(deltas, theo_a[:, 2], '-', color='green', alpha=0.5)
    # ax1.set_xlabel('Selection intensity δ')
    # ax1.set_ylabel('Frequency')
    # ax1.set_title('(a) Varying selection intensity')
    # ax1.legend()

    # --- x=r(n)---
    r_ns = np.linspace(2, 8, 13)
    delta_b = 0.01

    sim_b, theo_b = [], []
    total_points_b = len(r_ns)

    for i, r in enumerate(r_ns, 1):
        t0 = time.time()
        res_sim = run_batch_fast(TRIALS, N, n, c, mu, delta_b, r, r, beta, gamma, STEPS)
        res_theo = theoretical_stationary(N, n, c, delta_b, r, r, beta, gamma)
        sim_b.append(res_sim)
        theo_b.append(res_theo)
        elapsed = time.time() - t0



    print("=" * 80)
    sim_b = np.array(sim_b);
    theo_b = np.array(theo_b)
    ax2.plot(r_ns, sim_b[:, 0], 's', color='blue', label='Sim(C)')
    ax2.plot(r_ns, sim_b[:, 1], '^', color='red', label='Sim(D)')
    ax2.plot(r_ns, sim_b[:, 2], 'o', color='green', label='Sim(P)')
    ax2.plot(r_ns, theo_b[:, 0], '-', color='blue', alpha=0.5, label='Theo(C)')
    ax2.plot(r_ns, theo_b[:, 1], '-', color='red', alpha=0.5, label='Theo(D)')
    ax2.plot(r_ns, theo_b[:, 2], '-', color='green', alpha=0.5, label='Theo(P)')
    ax2.set_xlabel('Enhancement factor r')
    ax2.set_ylabel('Frequency')
    ax2.set_title('(b) Varying enhancement factor')
    ax2.legend()

    plt.tight_layout()
    plt.show()
