import torch
import torch.nn as nn
import numpy as np
import math
from concurrent.futures import ProcessPoolExecutor, as_completed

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

def P(x):
    alpha = 0.16
    c = 0.21
    return c * 2**(-alpha * x)

def create_data_by_complexity(n_bits: int = 7, m: int = 20, tol: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    lib = seed_truth_tables(n_bits, rng)
    Ks_lib = np.array([K for (_, K) in lib], float)
    K_min, K_max = float(Ks_lib.min()), float(Ks_lib.max())
    K_targets = np.linspace(K_min, K_max, m)

    ys, Ks, used = [], [], set()
    for Kt in K_targets:
        idx = int(np.argmin(np.abs(Ks_lib - Kt)))
        y0 = lib[idx][0]

        # try multiple times to get a unique y_star
        for attempt in range(5):
            y_star, K_star = refine_to_target_K(y0, Kt, tol, rng)
            key = y_star.tobytes()
            if key not in used:
                break
            # jitter and try again
            noise = (rng.random(len(y_star)) < 0.02).astype(np.uint8)
            y0 = y_star ^ noise  # use this as the new starting point
        # at this point, key might still be in used if we ran out of attempts,
        # but the probability is much lower; you could also raise an error here.
        used.add(key)
        ys.append(y_star); Ks.append(K_star)

    return ys, Ks, K_targets

def hamming_dist(Y1, Y2):
    #return the number of different bits between two binary vectors
    return torch.sum(Y1 != Y2).item()

def distance_matrix(Y):
    n = Y.shape[0]
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist_matrix[i, j] = hamming_dist(Y[i], Y[j])
    return dist_matrix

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

class FCN(nn.Module):
    """
    Fully-connected tanh network:
    input -> [Linear + tanh] * num_hidden_layers -> Linear -> output (1 logit)
    """
    def __init__(self, input_size=7, hidden_size=40, num_hidden_layers=10, output_size=1, activation=nn.Tanh()):
        super().__init__()
        layers = [nn.Linear(input_size, hidden_size), activation]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), activation]
        layers += [nn.Linear(hidden_size, output_size)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def sample_model(sigma_w: float,
                 n_bits: int = 7,
                 hidden: int = 40,
                 layers: int = 10,
                 activation=nn.Tanh(),
                 device=None) -> nn.Module:
    """
    Sample a network from the parameter prior:

    weights in layer l: N(0, sigma_w^2 / N_l)      where N_l = width of layer l
    biases in layer l: N(0, 0.1 * sigma_w^2 / N_l)
    """
    if device is None:
        device = torch.device('cpu')

    model = FCN(input_size=n_bits, hidden_size=hidden,
                num_hidden_layers=layers, output_size=1, activation=activation).to(device)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            width = m.out_features
            w_std = sigma_w / math.sqrt(width)                   # sqrt(sigma_w^2 / N_l)
            b_std = math.sqrt(0.1) * sigma_w / math.sqrt(width)  # sqrt(0.1*sigma_w^2 / N_l)
            with torch.no_grad():
                m.weight.normal_(mean=0.0, std=w_std)
                if m.bias is not None:
                    m.bias.normal_(mean=0.0, std=b_std)
    return model

def single_plasticity_experiment(
    X, Y1, Y2,
    tfinal: int,
    learning_rate: float,
    deltaT: int,
    model=None,
    sigma_w=1, n_bits=7, hidden=40, layers=10, device=None,
    tolerance=1e-4,                # pretrain loss target
    stop_tol=1e-3,                 # per-epoch mean diff between consecutive periods
    window=5,                      # how many consecutive periods must match
    max_pretrain_steps=20000,      # guard the pretrain loop
    sample_model=sample_model,
    activation=nn.Tanh(),
):
    device = torch.device(device) if device is not None else torch.device("cpu")

    model = sample_model(sigma_w=sigma_w, n_bits=n_bits, hidden=hidden, layers=layers, device=device, activation=activation)
    model.to(device)

    X  = X.float().to(device)
    Y1 = Y1.float().view(-1, 1).to(device)
    Y2 = Y2.float().view(-1, 1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    # ---------- Pretrain on Y1 ----------
    model.train()
    pre_steps = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(X), Y1)
        if loss.item() <= tolerance or pre_steps >= max_pretrain_steps:
            break
        loss.backward(); optimizer.step()
        pre_steps += 1

    # ---------- Alternating training ----------
    period = 2 * deltaT                   # full cycle (Y1-block + Y2-block)
    num_periods = tfinal // period
    T = num_periods * period              # we’ll only log full periods
    trajectory = torch.zeros((T, 2), device="cpu")   # [t, (loss_Y1, loss_Y2)]

    step = 0
    matched_streak = 0                    # count consecutive period matches

    for cyc in range(num_periods):
        for block_idx in range(2):        # 0: Y1 block, 1: Y2 block
            Y = Y1 if (block_idx == 0) else Y2
            for _ in range(deltaT):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                out = model(X)
                loss = criterion(out, Y)
                loss.backward(); optimizer.step()

                # log both task losses
                model.eval()
                with torch.no_grad():
                    loss_Y1 = criterion(model(X), Y1).item()
                    loss_Y2 = criterion(model(X), Y2).item()
                trajectory[step, 0] = loss_Y1
                trajectory[step, 1] = loss_Y2
                step += 1

        # ---------- periodicity check once we have at least 2 full periods ----------
        if step >= 2 * period:
            last = trajectory[step - period: step]             # shape [period, 2]
            prev = trajectory[step - 2*period: step - period]  # shape [period, 2]
            # mean absolute per-epoch diff across both losses
            mean_diff = torch.mean(torch.abs(last - prev)**2).item()

            if mean_diff <= stop_tol:
                matched_streak += 1
            else:
                matched_streak = 0

            # require 'window' consecutive matching periods to declare steady periodicity
            if matched_streak >= window:
                return trajectory[:step].clone()

    return trajectory[:step].clone()


def get_utopia_information(X, Y1, Y2, lr, deltaT, sample_model=sample_model, MC_runs = 5):
    final_utopias = np.zeros((MC_runs))
    final_variations = np.zeros((MC_runs))
    lengths = np.zeros((MC_runs))

    for i in range(MC_runs):
        traj = single_plasticity_experiment(X, Y1, Y2, 
                                    tfinal = 2500,
                                    learning_rate = lr, 
                                    deltaT = deltaT,
                                    activation=nn.Tanh(),
                                    sample_model=sample_model
                                    )

        traj = traj.numpy()  # convert to numpy array first
        traj = np.exp(-traj)  # convert losses to accuracies
        utopia_dist = np.linalg.norm(traj - np.array([1,1]), axis=1)
        final_utopia = np.mean(utopia_dist[-2*deltaT:])

        # Get the range in the last 2*deltaT trajectory points
        final_variation = np.max(traj[-2*deltaT:,0]) - np.min(traj[-2*deltaT:,0])

        final_utopias[i] = final_utopia
        final_variations[i] = final_variation
        lengths[i] = traj.shape[0]

    return final_utopias, final_variations, lengths

def binary_dataset(n: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """
    Return a tensor of shape (2**n, n) containing all n-bit binary numbers
    in increasing order (0 .. 2**n - 1), MSB first.
    """
    N = 1 << n
    vals = torch.arange(N, device=device, dtype=torch.long)        # 0..2**n-1
    bit_positions = torch.arange(n - 1, -1, -1, device=device)     # MSB -> LSB
    bits = (vals.unsqueeze(1) >> bit_positions) & 1                # (N, n) in {0,1}
    return bits.to(dtype)

def run_config(args):
    """
    Helper for parallel execution of a single (pair, lr, deltaT) configuration.
    Returns indices so the main process can place results correctly.
    """
    (pair_idx, i, j, lr_idx, dt_idx, lr, deltaT, X, Y, MC_runs) = args

    # Avoid oversubscribing CPU threads in each worker
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    Y1, Y2 = Y[i], Y[j]
    dist, variation, length = get_utopia_information(X, Y1, Y2, lr, deltaT, MC_runs=MC_runs)
    return pair_idx, lr_idx, dt_idx, dist, variation, length

if __name__ == "__main__":

    ys, Ks, K_targets = create_data_by_complexity(n_bits=7, m=100, tol=1.0, seed=0)

    X = binary_dataset(n=7)
    Y = torch.tensor(ys[30:60])
    K_values = np.array(Ks[30:60])

    nss = P(K_values)
    nss = np.log2(nss)

    distance_matrix = distance_matrix(Y)

    pairs, d_sel, n_sel, dist_levels, nss_levels = sample_3x3_distance_nss_grid(
        distance_matrix, nss, agg="sum", random_state=0
    )

    for (i, j), d, n in zip(pairs, d_sel, n_sel):
        print(f"Pair: ({i}, {j}) - Dist: {d:.1f}, NSS_sum: {n:.4f}")

    lrs = [1e-4, 10**(-3.5), 1e-3, 10**(-2.5), 1e-2, 10**(-1.5)]
    deltaTs = [1, 5, 10, 25, 50, 100]

    MC_runs = 10
    num_pairs = len(pairs)
    n_lr = len(lrs)
    n_dt = len(deltaTs)

    # Preallocate per-pair containers
    distances_all = [np.zeros((n_lr, n_dt, MC_runs)) for _ in range(num_pairs)]
    variations_all = [np.zeros((n_lr, n_dt, MC_runs)) for _ in range(num_pairs)]
    lengths_all    = [np.zeros((n_lr, n_dt, MC_runs)) for _ in range(num_pairs)]

    # Build task list: one task per (pair, lr, deltaT)
    tasks = []
    for p_idx, (i, j) in enumerate(pairs):
        for lr_idx, lr in enumerate(lrs):
            for dt_idx, deltaT in enumerate(deltaTs):
                tasks.append((p_idx, i, j, lr_idx, dt_idx, lr, deltaT, X, Y, MC_runs))

    max_workers = 8

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_config, t) for t in tasks]

        total = len(futures)
        completed = 0
        print(f"Launching {total} configs with {max_workers} workers...")

        for fut in as_completed(futures):
            p_idx, lr_idx, dt_idx, dist, variation, length = fut.result()
            distances_all[p_idx][lr_idx, dt_idx] = dist
            variations_all[p_idx][lr_idx, dt_idx] = variation
            lengths_all[p_idx][lr_idx, dt_idx]    = length

            completed += 1
            if completed % 10 == 0 or completed == total:
                pct = 100.0 * completed / total
                print(f"[Progress] {completed}/{total} ({pct:.1f}%) done", flush=True)

    # Rebuild DataSet in the same structure as before
    DataSet = []
    for p_idx, (i, j) in enumerate(pairs):
        distances  = distances_all[p_idx]
        variations = variations_all[p_idx]
        lengths    = lengths_all[p_idx]

        DataSet.append({
            "pair": (i, j),
            "distances": distances,
            "variations": variations,
            "lengths": lengths,
            "dist_level": distance_matrix[i, j],
            "nss_level": np.array([nss[i], nss[j]])
        })

    np.save("data/DataSet_parallel.npy", DataSet)