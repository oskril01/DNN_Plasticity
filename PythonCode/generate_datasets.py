import math, numpy as np

def _lz76_count(s: str) -> int:
    i = 0; n = len(s); c = 0
    while i < n:
        L = 1
        while i + L <= n and s[i:i+L] in s[:i]:
            L += 1
        c += 1
        i += L
    return c

def lz76_complexity(bits01: np.ndarray) -> float:
    """
    K(x) = log2(n) if x is all-0 or all-1;
           otherwise log2(n) * (Nw(x) + Nw(x_rev)) / 2
    where n = len(x) = 2^d and Nw is LZ76 phrase count.
    """
    s = "".join("1" if b else "0" for b in bits01.astype(int).tolist())
    n = len(s)
    if n == 0: return 0.0
    if s.count("0") == n or s.count("1") == n:
        return math.log2(n)
    return math.log2(n) * 0.5 * (_lz76_count(s) + _lz76_count(s[::-1]))

def lex_inputs(n_bits: int) -> np.ndarray:
    N = 1 << n_bits
    vals = np.arange(N, dtype=np.uint32)
    shifts = np.arange(n_bits-1, -1, -1, dtype=np.uint32)
    return ((vals[:, None] >> shifts) & 1).astype(np.uint8)  # shape (2^n, n)

def parity_labels(X: np.ndarray, k: int) -> np.ndarray:
    return (X[:, :k].sum(1) & 1).astype(np.uint8)

def periodic_blocks(N: int, block: int) -> np.ndarray:
    return (((np.arange(N) // block) & 1) > 0).astype(np.uint8)

def threshold_labels(X: np.ndarray, w: np.ndarray, b: float=0.0) -> np.ndarray:
    Z = 2*X - 1   # {-1,+1}
    return (Z @ w > b).astype(np.uint8)

def seed_truth_tables(n_bits: int, rng: np.random.Generator, n_rand: int=200):
    X = lex_inputs(n_bits); N = X.shape[0]
    seeds = []

    # extremes
    for y in [np.zeros(N, np.uint8), np.ones(N, np.uint8)]:
        seeds.append((y, lz76_complexity(y)))

    # coordinates and parities
    for j in range(n_bits):
        y = X[:, j].astype(np.uint8); seeds.append((y, lz76_complexity(y)))
    for k in range(1, n_bits+1):
        y = parity_labels(X, k); seeds.append((y, lz76_complexity(y)))

    # periodic patterns
    for block in [1,2,3,4,6,8,12,16,24,32]:
        if block <= N:
            y = periodic_blocks(N, block); seeds.append((y, lz76_complexity(y)))

    # linear thresholds
    for _ in range(60):
        w = rng.normal(size=n_bits)
        y = threshold_labels(X, w)
        seeds.append((y, lz76_complexity(y)))

    # random near-max K
    for _ in range(n_rand):
        y = rng.integers(0,2,size=N, dtype=np.uint8)
        seeds.append((y, lz76_complexity(y)))

    # dedupe
    uniq = {}
    for y, K in seeds:
        key = y.tobytes()
        if key not in uniq:
            uniq[key] = (y, K)
    return list(uniq.values())  # list of (y, K)

def refine_to_target_K(y0: np.ndarray, K_target: float, tol: float,
                       rng: np.random.Generator, max_steps: int=4000) -> tuple[np.ndarray, float]:
    y = y0.copy(); K = lz76_complexity(y)
    N = len(y)
    best, bestK, best_err = y, K, abs(K - K_target)

    def propose(curr):
        # mix single flips and block flips
        if rng.random() < 0.4:
            L = 1 << rng.integers(0, int(np.log2(N))+1)  # power-of-two block
            i = rng.integers(0, N); j = min(N, i + L)
            cand = curr.copy(); cand[i:j] ^= 1; return cand
        else:
            m = rng.integers(1, min(4, max(2, N//128))+1)
            idx = rng.choice(N, size=m, replace=False)
            cand = curr.copy(); cand[idx] ^= 1; return cand

    if best_err <= tol:
        return best, bestK

    for _ in range(max_steps):
        cand = propose(best)
        Kc = lz76_complexity(cand)
        errc = abs(Kc - K_target)
        if errc + 1e-9 < best_err:
            best, bestK, best_err = cand, Kc, errc
            if best_err <= tol:
                break
    return best, bestK

def create_data_by_complexity(n_bits: int = 7, m: int = 20, tol: float = 1.0, seed: int = 0):
    """
    Returns ~m truth tables y (length 2^n) with LZ76 K values spread across range.
    """
    rng = np.random.default_rng(seed)
    lib = seed_truth_tables(n_bits, rng)
    Ks_lib = np.array([K for (_, K) in lib], float)
    K_min, K_max = float(Ks_lib.min()), float(Ks_lib.max())
    K_targets = np.linspace(K_min, K_max, m)

    ys, Ks, used = [], [], set()
    for Kt in K_targets:
        idx = int(np.argmin(np.abs(Ks_lib - Kt)))
        y0 = lib[idx][0]
        y_star, K_star = refine_to_target_K(y0, Kt, tol, rng)
        key = y_star.tobytes()
        if key in used:  # jitter and try again
            noise = (np.random.rand(len(y_star)) < 0.02).astype(np.uint8)
            y_star, K_star = refine_to_target_K(y_star ^ noise, Kt, tol, rng, max_steps=2000)
            key = y_star.tobytes()
        used.add(key)
        ys.append(y_star); Ks.append(K_star)
    return ys, Ks, K_targets


def sample_3x3_distance_nss_grid(D, nss, agg="mean",
                                 quantiles=(1/6, 0.5, 5/6),
                                 random_state=None):
    """
    Choose ~9 pair samples spanning 3 distance levels and 3 avg-NSS levels.

    Parameters
    ----------
    D : (n, n) array
        Distance matrix.
    nss : (n,) array
        NSS values per index.
    agg : {"mean", "min", "max"}, optional
        How to aggregate the two NSS values of a pair.
    quantiles : iterable of 3 floats, optional
        Quantiles to define low/mid/high levels for distance and NSS.
    random_state : int or None
        Seed for reproducibility (used only for the starting tie-break).

    Returns
    -------
    pairs : list of (i, j)
        Selected index pairs.
    d_sel : array
        Distances for selected pairs.
    n_sel : array
        Aggregated NSS for selected pairs.
    dist_levels : array (3,)
        Target distance levels (low/mid/high).
    nss_levels : array (3,)
        Target NSS levels (low/mid/high).
    """

    D = np.asarray(D)
    nss = np.asarray(nss)
    assert D.shape[0] == D.shape[1] == nss.shape[0]

    n = D.shape[0]
    i_idx, j_idx = np.triu_indices(n, k=1)  # all unordered pairs
    d_vals = D[i_idx, j_idx]

    if agg == "mean":
        n_vals = 0.5 * (nss[i_idx] + nss[j_idx])
    elif agg == "min":
        n_vals = np.minimum(nss[i_idx], nss[j_idx])
    elif agg == "max":
        n_vals = np.maximum(nss[i_idx], nss[j_idx])
    elif agg == "sum":
        n_vals = nss[i_idx] + nss[j_idx]
    else:
        raise ValueError("agg must be 'mean', 'min', 'max', or 'sum'")

    m = d_vals.size
    if m < 9:
        raise ValueError(f"Need at least 9 pairs, found only {m}.")

    # 1) target levels (low/mid/high) from quantiles
    quantiles = np.asarray(quantiles, dtype=float)
    if quantiles.shape[0] != 3:
        raise ValueError("quantiles must have length 3 (low, mid, high).")

    dist_levels = np.quantile(d_vals, quantiles)
    nss_levels  = np.quantile(n_vals, quantiles)

    # 2) normalize data so D and NSS are comparable when computing distances
    def normalize(x):
        xmin, xmax = x.min(), x.max()
        return (x - xmin) / (xmax - xmin) if xmax > xmin else np.zeros_like(x)

    d_norm = normalize(d_vals)
    n_norm = normalize(n_vals)
    pts = np.column_stack([d_norm, n_norm])  # (m, 2)

    # 3) build 3x3 target grid in normalized space
    d_targets = normalize(dist_levels)
    n_targets = normalize(nss_levels)
    grid_targets = np.array([(dx, nx)
                             for nx in n_targets
                             for dx in d_targets])  # 9 x 2

    rng = np.random.default_rng(random_state)
    chosen_idx = []
    used = np.zeros(m, dtype=bool)

    # 4) for each grid point, pick closest unused sample
    for gx, gy in grid_targets:
        tgt = np.array([gx, gy])
        # squared Euclidean distance to all candidates
        diff = pts - tgt
        dist2 = np.sum(diff**2, axis=1)

        # exclude already used points
        dist2[used] = np.inf
        k = np.argmin(dist2)
        if not np.isfinite(dist2[k]):
            # no unused points left (very unlikely if m >> 9)
            break
        chosen_idx.append(k)
        used[k] = True

    # map back to pairs and values
    chosen_idx = np.array(chosen_idx, dtype=int)
    pairs = [(int(i_idx[k]), int(j_idx[k])) for k in chosen_idx]
    d_sel = d_vals[chosen_idx]
    n_sel = n_vals[chosen_idx]

    return pairs, d_sel, n_sel, dist_levels, nss_levels
