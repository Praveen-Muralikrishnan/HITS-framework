import numpy as np
import mdtraj as md

def wrap_angle_rad(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi

def _choice(rng: np.random.Generator, arr: np.ndarray, k: int) -> np.ndarray: ## random choice without replacement
    if k <= 0 or len(arr) == 0:
        return np.array([], dtype=np.int64)
    if k >= len(arr):
        return arr.copy()
    return rng.choice(arr, size=k, replace=False)

def _bin_2d(x, y, x_edges, y_edges):
    xb = np.searchsorted(x_edges, x, side="right") - 1
    yb = np.searchsorted(y_edges, y, side="right") - 1
    valid = (xb >= 0) & (xb < len(x_edges) - 1) & (yb >= 0) & (yb < len(y_edges) - 1)
    bin_id = np.full_like(xb, fill_value=-1, dtype=np.int64)
    bin_id[valid] = xb[valid] * (len(y_edges) - 1) + yb[valid]
    return bin_id, valid

def select_ala2_subset_phi_psi(
    dataset,
    limit: int,
    seed: int,
    pdb_path: str,
    scan_size: int = 16384,
    # state bins
    n_bins_phi_psi: int = 72,      # 5° bins over [-pi, pi]
    min_per_state_bin: int = 10,
    # transition bins
    n_bins_dphi_dpsi: int = 60,
    n_step_bins: int = 10,
    # barrier boost
    barrier_q_lo: float = 0.50,
    barrier_q_hi: float = 0.99,
    eps: float = 1e-12,
):
    """
    dataset: your deterministic-lag ALA2Dataset instance
             (must have .data and .data0_idx and .lags and .max_lag)
    Returns: selected_idx (np.int64), info dict
    """
    rng = np.random.default_rng(seed)

    n_avail = len(dataset) ## total length
    limit = min(int(limit), int(n_avail)) ## limit (eg. 100k datapoints)

    n_ens = int(round(0.70 * limit)) ## number of datapoints representing ensemble of initial configs
    n_trn = int(round(0.20 * limit)) ## number of datapoints representing big transitions
    n_bar = limit - n_ens - n_trn ## number of datapoints to boost barrier region sampling better

    # Load topology once
    top = md.load_pdb(pdb_path).topology

    # Atom-count sanity check
    x0_0 = dataset.data[int(dataset.data0_idx[0])]
    if top.n_atoms != x0_0.shape[0]:
        raise ValueError(
            f"Topology atoms ({top.n_atoms}) != coords atoms ({x0_0.shape[0]}). "
            "Provide a PDB that matches your coordinate ordering."
        )

    # --- Compute phi/psi for x0 and xt in chunks ---
    all_idx = np.arange(n_avail, dtype=np.int64)
    phi_t = np.empty(n_avail, dtype=np.float64)
    psi_t = np.empty(n_avail, dtype=np.float64)
    phi_tp = np.empty(n_avail, dtype=np.float64)
    psi_tp = np.empty(n_avail, dtype=np.float64)

    for start in range(0, n_avail, scan_size):
        end = min(start + scan_size, n_avail)
        idxs = all_idx[start:end]

        x0_xyz = np.empty((len(idxs), top.n_atoms, 3), dtype=np.float32)
        xt_xyz = np.empty((len(idxs), top.n_atoms, 3), dtype=np.float32)

        for j, i in enumerate(idxs):
            i = int(i)
            lag = int(dataset.lags[i])
            data0_idx = int(dataset.data0_idx[i])
            x0_xyz[j] = dataset.data[data0_idx]
            xt_xyz[j] = dataset.data[data0_idx + lag]

        traj0 = md.Trajectory(xyz=x0_xyz, topology=top)
        trajt = md.Trajectory(xyz=xt_xyz, topology=top)

        _, ph0 = md.compute_phi(traj0)
        _, ps0 = md.compute_psi(traj0)
        _, pht = md.compute_phi(trajt)
        _, pst = md.compute_psi(trajt)

        phi_t[start:end] = ph0[:, 0]
        psi_t[start:end] = ps0[:, 0]
        phi_tp[start:end] = pht[:, 0]
        psi_tp[start:end] = pst[:, 0]

    phi_t = wrap_angle_rad(phi_t)
    psi_t = wrap_angle_rad(psi_t)
    phi_tp = wrap_angle_rad(phi_tp)
    psi_tp = wrap_angle_rad(psi_tp)

    dphi = wrap_angle_rad(phi_tp - phi_t)
    dpsi = wrap_angle_rad(psi_tp - psi_t)
    step_r = np.sqrt(dphi**2 + dpsi**2)

    # --- Bin edges ---
    phi_edges = np.linspace(-np.pi, np.pi, n_bins_phi_psi + 1)
    psi_edges = np.linspace(-np.pi, np.pi, n_bins_phi_psi + 1)
    dphi_edges = np.linspace(-np.pi, np.pi, n_bins_dphi_dpsi + 1)
    dpsi_edges = np.linspace(-np.pi, np.pi, n_bins_dphi_dpsi + 1)

    # =========================
    # 70% Ensemble-faithful
    # =========================
    state_bin, valid = _bin_2d(phi_t, psi_t, phi_edges, psi_edges) ## assign datapts to bins
    ## Keep only valid bins that's within the edges
    idx_valid = all_idx[valid]
    bin_valid = state_bin[valid]

    unique_bins = np.unique(bin_valid[bin_valid >= 0]) ## find bins that contain points, ignore empty bins
    bin_to_inds = {b: idx_valid[bin_valid == b] for b in unique_bins} ## hashmap from bin index to datapts in bins
    pops = np.array([len(bin_to_inds[b]) for b in unique_bins], dtype=np.int64) ## num datapts in each bin
    pop_sum = pops.sum() ## sum of datapts (total considered)

    alloc = np.floor(n_ens * (pops / max(pop_sum, 1))).astype(np.int64) ## num datapts to sample from each bin
    alloc = np.maximum(alloc, np.minimum(min_per_state_bin, pops)) ## include rare regions that might get cut out 

    # Fix sum exactly
    if alloc.sum() > n_ens: ## if allocated more than the number of datapts required
        excess = int(alloc.sum() - n_ens)
        order = np.argsort(-alloc) ## sort from largest to smallest
        for j in order: ## remove datapts from largest bin first
            if excess <= 0:
                break
            reducible = max(int(alloc[j]) - 1, 0)
            take = min(reducible, excess)
            alloc[j] -= take
            excess -= take
    elif alloc.sum() < n_ens:
        deficit = int(n_ens - alloc.sum())
        remaining = pops - alloc
        while deficit > 0 and remaining.sum() > 0:
            probs = remaining / remaining.sum()
            pick = rng.choice(len(unique_bins), p=probs)
            alloc[pick] += 1
            remaining[pick] -= 1
            deficit -= 1

    ens_sel = []
    for b, k in zip(unique_bins, alloc):
        ens_sel.append(_choice(rng, bin_to_inds[b], int(k)))
    ens_sel = np.unique(np.concatenate(ens_sel)) if len(ens_sel) else np.array([], dtype=np.int64)

    # =========================
    # 20% Transition-diverse
    # =========================
    
    ## Map every datapt to a bin and a step size
    trn_bin, trn_valid = _bin_2d(dphi, dpsi, dphi_edges, dpsi_edges)
    trn_idx = all_idx[trn_valid]
    trn_bin = trn_bin[trn_valid]
    r = step_r[trn_valid]

    trn_sel = np.array([], dtype=np.int64)
    if n_trn > 0 and len(r) > 0:
        q_edges = np.quantile(r, np.linspace(0, 1, n_step_bins + 1)) ## split step sizes into buckets (binning based on r)
        q_edges = np.unique(q_edges)

        if len(q_edges) < 3: ## if the data is degenerate (lots of identical r)
            step_bin = np.zeros_like(r, dtype=np.int64)
            n_step_eff = 1
        else:
            step_bin = np.searchsorted(q_edges, r, side="right") - 1
            step_bin = np.clip(step_bin, 0, len(q_edges) - 2) ## step-size quantile bucket for each datapoint
            n_step_eff = len(q_edges) - 1

        groups = {}
        for s in range(n_step_eff):
            m = (step_bin == s)
            if not np.any(m):
                continue
            bins_s = trn_bin[m]
            idx_s = trn_idx[m]
            for b in np.unique(bins_s[bins_s >= 0]):
                groups[(s, b)] = idx_s[bins_s == b]

        gkeys = list(groups.keys())
        if len(gkeys) > 0:
            base_k = n_trn // len(gkeys)
            rem = n_trn - base_k * len(gkeys)

            picked = []
            for gk in gkeys:
                picked.append(_choice(rng, groups[gk], base_k))
            picked = np.concatenate(picked) if len(picked) else np.array([], dtype=np.int64)

            caps = np.array([max(len(groups[gk]) - base_k, 0) for gk in gkeys], dtype=np.int64)
            while rem > 0 and caps.sum() > 0:
                probs = caps / caps.sum()
                gi = rng.choice(len(gkeys), p=probs)
                gk = gkeys[gi]
                candidates = np.setdiff1d(groups[gk], picked, assume_unique=False)
                if len(candidates) > 0:
                    new_one = _choice(rng, candidates, 1)
                    picked = np.concatenate([picked, new_one])
                    caps[gi] -= 1
                    rem -= 1
                else:
                    caps[gi] = 0

            trn_sel = np.unique(picked)

    # =========================
    # 10% Barrier-boost
    # =========================
    n_cells = (len(phi_edges) - 1) * (len(psi_edges) - 1)
    counts = np.zeros(n_cells, dtype=np.int64)
    for b in unique_bins:
        counts[b] = len(bin_to_inds[b])

    p = counts / max(counts.sum(), 1)
    F = -np.log(p + eps)
    occ = counts > 0
    F_occ = F[occ]

    bar_sel = np.array([], dtype=np.int64)
    if n_bar > 0 and F_occ.size > 0:
        lo = np.quantile(F_occ, barrier_q_lo)
        hi = np.quantile(F_occ, barrier_q_hi)
        barrier_bins = np.where(occ & (F >= lo) & (F <= hi))[0]

        if len(barrier_bins) > 0:
            per_bin = max(n_bar // len(barrier_bins), 0)
            rem = n_bar - per_bin * len(barrier_bins)

            picked = []
            for b in barrier_bins:
                picked.append(_choice(rng, bin_to_inds.get(b, np.array([], dtype=np.int64)), per_bin))
            picked = np.concatenate(picked) if len(picked) else np.array([], dtype=np.int64)

            caps = np.array([max(len(bin_to_inds.get(b, [])) - per_bin, 0) for b in barrier_bins], dtype=np.int64)
            while rem > 0 and caps.sum() > 0:
                probs = caps / caps.sum()
                bi = rng.choice(len(barrier_bins), p=probs)
                b = barrier_bins[bi]
                candidates = np.setdiff1d(bin_to_inds.get(b, np.array([], dtype=np.int64)), picked, assume_unique=False)
                if len(candidates) > 0:
                    new_one = _choice(rng, candidates, 1)
                    picked = np.concatenate([picked, new_one])
                    caps[bi] -= 1
                    rem -= 1
                else:
                    caps[bi] = 0

            bar_sel = np.unique(picked)
    
    return ens_sel, trn_sel, bar_sel ## for analysis
    
    # --- Merge & top-up to the limit to compensate for oerlaps ---
    selected = np.unique(np.concatenate([ens_sel, trn_sel, bar_sel])).astype(np.int64)
    if len(selected) > limit:
        selected = _choice(rng, selected, limit)
    elif len(selected) < limit:
        remaining = np.setdiff1d(all_idx, selected, assume_unique=False)
        topup = _choice(rng, remaining, limit - len(selected))
        selected = np.concatenate([selected, topup]).astype(np.int64)

    rng.shuffle(selected)

    info = {
        "limit": int(limit),
        "n_avail": int(n_avail),
        "n_ens_target": int(n_ens),
        "n_trn_target": int(n_trn),
        "n_bar_target": int(n_bar),
        "n_unique": int(len(np.unique(selected))),
    }
    return selected, info
