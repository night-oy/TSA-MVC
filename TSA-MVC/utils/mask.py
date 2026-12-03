import numpy as np

def generate_missing_mask(N, V, missing_rate, ensure_one=False, seed=None):
    if seed is not None:
        np.random.seed(seed)
    total_pairs = N * V
    n_missing = int(total_pairs * missing_rate)
    M = np.ones((N, V), dtype=bool)
    if ensure_one:
        indices = [(i, v) for i in range(N) for v in range(V)]
        np.random.shuffle(indices)
        ones_per_row = np.full(N, V)
        missing_added = 0
        for i, v in indices:
            if missing_added >= n_missing:
                break
            if ones_per_row[i] > 1:
                M[i, v] = False
                ones_per_row[i] -= 1
                missing_added += 1
    else:
        flat = M.ravel()
        missing_idx = np.random.choice(total_pairs, n_missing, replace=False)
        flat[missing_idx] = False
        M = flat.reshape((N, V))
    return M