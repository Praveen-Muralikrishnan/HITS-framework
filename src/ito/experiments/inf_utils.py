from __future__ import annotations
import json
import os
import sys
# Add the project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
# print(project_root)
sys.path.insert(0, project_root)

import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import hydra
from omegaconf import DictConfig
from scipy.stats import wasserstein_distance
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Union
from tqdm import tqdm
import torch
from data.utils import build_ordering
import parmed as pmd

def set_batch_positions(batch, coords_np: np.ndarray):
    """
    Update 'batch' in-place so that its coordinates become coords_np (B, N, 3) in nm.
    Assumes each data.x holds atomic coordinates (float tensor).
    """
    # Ensure torch tensor with correct dtype/device
    coords = torch.as_tensor(coords_np, dtype=torch.float32, device=batch.x.device)
    
    # Split the batch into individual graphs
    data_list = batch.to_data_list()
    
    if len(data_list) != coords.shape[0]:
        raise ValueError(f"coords batch size {coords.shape[0]} "
                         f"does not match data_list size {len(data_list)}")

    # Assign coordinates back to each subgraph
    for data, new_pos in zip(data_list, coords):
        if new_pos.shape != data.x.shape:
            raise ValueError(f"Coordinate shape mismatch for graph: "
                             f"expected {data.x.shape}, got {new_pos.shape}")
        data.x = new_pos.clone()

    # Re-collate back into a single Batch object
    from torch_geometric.data import Batch
    batch_new = Batch.from_data_list(data_list).to(batch.x.device)

    # Copy updated attributes into the original batch reference (so references remain valid)
    batch.x = batch_new.x
    batch.batch = batch_new.batch
    if hasattr(batch, "ptr"):
        batch.ptr = batch_new.ptr

    return batch

# ---------------------------------------------------------------


def _stack_traj(frames_list: list[np.ndarray]) -> np.ndarray:
    """
    frames_list: list of frames shaped (B, N, 3).
    Returns traj shaped (B, T, N, 3).
    """
    return np.stack(frames_list, axis=1)


def _append_and_clip(accum: list[np.ndarray], new_traj_BTNC: np.ndarray, keep_until_idx: int) -> None:
    """
    Append frames 1..keep_until_idx from a chunk trajectory that includes the starting frame at index 0.
    new_traj_BTNC: (B, T_chunk+1, N, 3); index 0 is the starting (already accepted) frame.
    keep_until_idx: last accepted index within this chunk (>= 0).
    """
    if keep_until_idx <= 0:
        return
    # slice 1..keep_until_idx inclusive
    for t in range(1, keep_until_idx + 1):
        accum.append(new_traj_BTNC[:, t, :, :])


def _choose_resume_from_chunk_single(traj_TNC_model, eq, inf_cfg):
    """
    traj_TNC_model: (T_chunk+1, N, 3) in MODEL scale
    Returns:
      last_ok_idx: int
      last_ok_frame_model: (N,3) in MODEL scale (unchanged)
      rep: CheckReport
    """
    # 1) convert a view to PHYSICAL (nm) for all verifications
    traj_TNC_phys = _to_phys(traj_TNC_model, inf_cfg)

    # 2) do the usual checks on PHYSICAL coords
    rep = global_traj_check(traj_TNC_phys, eq)
    if rep.ok:
        last_ok_idx = traj_TNC_phys.shape[0] - 1
    elif rep.ok_relaxed:
        last_ok_idx = traj_TNC_phys.shape[0] - 1
    else:
        last_ok_idx, _ = first_rejected_frame(traj_TNC_phys, eq)   # returns index in phys space
        if last_ok_idx < 0:
            # first frame already bad: nothing new accepted
            return 0, traj_TNC_model[0], rep

    # 3) return the frame in ORIGINAL (MODEL) scale
    last_ok_frame_model = traj_TNC_model[last_ok_idx]
    return last_ok_idx, last_ok_frame_model, rep


def _choose_resume_from_chunk_batch(traj_BTNC_model, eq, inf_cfg):
    """
    traj_BTNC_model: (B, T_chunk+1, N, 3) in MODEL scale
    Returns:
      last_ok_idx: int
      last_ok_frame_model: (N,3) in MODEL scale (from winner)
      winner_idx: int
    """
    B = traj_BTNC_model.shape[0]

    # 1) PHYSICAL views for checks
    traj_list_phys = [ _to_phys(traj_BTNC_model[b], inf_cfg) for b in range(B) ]

    # 2) score BoN in PHYSICAL space
    best_last_frame_phys, goodness = score_trajs(traj_list_phys, eq, getattr(inf_cfg, "thresholds", None))
    winner_idx = int(np.argmax(goodness))

    # 3) DFS boundary on PHYSICAL winner
    last_ok_idx, _ = first_rejected_frame(traj_list_phys[winner_idx], eq)
    if last_ok_idx < 0:
        # starting frame invalid
        last_ok_idx = 0

    # 4) return the MODEL-scale last-OK frame of the winner
    last_ok_frame_model = traj_BTNC_model[winner_idx, last_ok_idx]
    return last_ok_idx, last_ok_frame_model, winner_idx

###
###
## Functions in inference_sampler.py
###
###

# =========================
# Data classes
# =========================

@dataclass
class CheckReport:
    ok: bool
    ok_relaxed: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)

# keep it minimal
@dataclass
class EqMetrics:
    bonds: np.ndarray              # (Nb,2) in PRMTOP/PDB/model index space (same order)
    angles: np.ndarray             # (Na,3)
    r0: np.ndarray                 # (Nb,) in nm
    theta0: np.ndarray             # (Na,) in rad
    bond_tol_strict: np.ndarray
    bond_tol_relax: np.ndarray
    ang_tol_strict: np.ndarray
    ang_tol_relax: np.ndarray
    w1_bond_strict: float = 0.007
    w1_bond_relax:  float = 0.010
    w1_angle_strict: float = np.deg2rad(6.0)
    w1_angle_relax:  float = np.deg2rad(9.0)
    min_dist_hard_floor: float = 0.09
    min_dist_5pct_strict: float = 0.19
    min_dist_5pct_relax:  float = 0.17
    units: str = "nanometer"
        
# =========================
# Small helpers
# =========================

def _angle_triplet(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    v1 = p1 - p2
    v2 = p3 - p2
    v1n = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-12)
    v2n = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-12)
    cos = np.sum(v1n * v2n, axis=-1).clip(-1.0, 1.0)
    return np.arccos(cos)  # radians

# def _pairwise_min_and_p5(frame: np.ndarray) -> Tuple[float, float]:
#     """Return (min distance, 5th percentile distance) in nm for a single frame (N,3)."""
#     N = frame.shape[0]
#     if N <= 1:
#         return np.inf, np.inf
#     # vectorized pairwise distances (upper triangle)
#     i, j = np.triu_indices(N, k=1)
#     d = np.linalg.norm(frame[i] - frame[j], axis=1)
#     if d.size == 0:
#         return np.inf, np.inf
#     return float(np.min(d)), float(np.percentile(d, 5))

def _pairwise_min_and_p5(frame: np.ndarray,
                         eq=None) -> Tuple[float, float]:
    """
    Return (min distance, 5th percentile distance) in nm for a single frame (N,3),
    excluding bonded (1–2) and 1–3 neighbor pairs if eq provided.
    """
    N = frame.shape[0]
    if N <= 1:
        return np.inf, np.inf

    # All unique pairs
    i_all, j_all = np.triu_indices(N, k=1)
    pairs_all = np.stack([i_all, j_all], axis=1)

    if eq is not None:
        # 1–2 pairs
        bonded = set(map(tuple, map(sorted, eq.bonds.tolist())))
        # 1–3 pairs from angles
        angle_pairs = {(a[0], a[2]) if a[0] < a[2] else (a[2], a[0])
                       for a in eq.angles.tolist()}
        bonded |= angle_pairs

        # optional: include 1–4 exclusions if you store dihedrals
        exclude = bonded
        mask = np.array([(i, j) not in exclude for i, j in pairs_all])
        pairs = pairs_all[mask]
    else:
        pairs = pairs_all

    if pairs.size == 0:
        return np.inf, np.inf

    # Compute distances only for non-excluded pairs
    d = np.linalg.norm(frame[pairs[:, 0]] - frame[pairs[:, 1]], axis=1)
    return float(np.min(d)), float(np.percentile(d, 5))

# =========================
# Public API
# =========================

def _to_phys(arr, inf_cfg):
    # model -> physical (nm)
    std  = float(getattr(inf_cfg, "std", 1.0))
    mean = float(getattr(inf_cfg, "mean", 0.0))
    return arr * std + mean

def _is_scaled(inf_cfg):
    return (getattr(inf_cfg, "phys_std", 1.0) != 1.0) or (getattr(inf_cfg, "phys_mean", 0.0) != 0.0)


# def extract_eq_bonds_angles(pdb: str, prmtop: str, inf_cfg) -> EqMetrics:
#     parm = pmd.load_file(prmtop, xyz=pdb)  # PDB coords in Å
#     if parm.coordinates is None:
#         raise ValueError("No coordinates in ParmEd structure; pass xyz=pdb.")
#     xyz_nm = np.asarray(parm.coordinates, dtype=float) / 10.0  # Å -> nm

#     # Bonds (indices in PRMTOP order — same as your model by assumption)
#     bonds_idx, r0_list = [], []
#     for b in parm.bonds:
#         i, j = b.atom1.idx, b.atom2.idx
#         bonds_idx.append((i, j))
#         if b.type is not None and getattr(b.type, "req", None) is not None:
#             r0_list.append(float(b.type.req) / 10.0)  # Å->nm
#         else:
#             r0_list.append(float(np.linalg.norm(xyz_nm[i] - xyz_nm[j])))

#     bonds = np.array(bonds_idx, dtype=int)
#     r0 = np.array(r0_list, dtype=float) if r0_list else np.zeros((0,), dtype=float)

#     # Angles (indices in same space)
#     def _angle_geom(p1, p2, p3):
#         v1, v2 = p1 - p2, p3 - p2
#         v1 /= (np.linalg.norm(v1) + 1e-12)
#         v2 /= (np.linalg.norm(v2) + 1e-12)
#         return float(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0)))

#     angles_idx, theta0_list = [], []
#     for a in parm.angles:
#         i, j, k = a.atom1.idx, a.atom2.idx, a.atom3.idx
#         angles_idx.append((i, j, k))
#         if a.type is not None and getattr(a.type, "theteq", None) is not None:
#             theta0_list.append(np.deg2rad(float(a.type.theteq)))
#         else:
#             theta0_list.append(_angle_geom(xyz_nm[i], xyz_nm[j], xyz_nm[k]))

#     angles = np.array(angles_idx, dtype=int)
#     theta0 = np.array(theta0_list, dtype=float) if theta0_list else np.zeros((0,), dtype=float)

#     # Tolerances (already nm/rad in your nm-world config)
#     bond_abs_strict = getattr(inf_cfg, "bond_abs_strict_A", 0.008)
#     bond_rel_strict = getattr(inf_cfg, "bond_rel_strict", 0.08)
#     bond_abs_relax  = getattr(inf_cfg, "bond_abs_relax_A", 0.012)
#     bond_rel_relax  = getattr(inf_cfg, "bond_rel_relax", 0.12)

#     ang_abs_strict = np.deg2rad(getattr(inf_cfg, "angle_abs_strict_deg", 8.0))
#     ang_rel_strict = getattr(inf_cfg, "angle_rel_strict", 0.08)
#     ang_abs_relax  = np.deg2rad(getattr(inf_cfg, "angle_abs_relax_deg", 12.0))
#     ang_rel_relax  = getattr(inf_cfg, "angle_rel_relax", 0.12)

#     bond_tol_strict = np.maximum(bond_abs_strict, bond_rel_strict * r0) if r0.size else np.zeros((0,))
#     bond_tol_relax  = np.maximum(bond_abs_relax,  bond_rel_relax  * r0) if r0.size else np.zeros((0,))
#     ang_tol_strict  = np.maximum(ang_abs_strict, ang_rel_strict * theta0) if theta0.size else np.zeros((0,))
#     ang_tol_relax   = np.maximum(ang_abs_relax,  ang_rel_relax  * theta0) if theta0.size else np.zeros((0,))

#     return EqMetrics(
#         bonds=bonds, angles=angles, r0=r0, theta0=theta0,
#         bond_tol_strict=bond_tol_strict, bond_tol_relax=bond_tol_relax,
#         ang_tol_strict=ang_tol_strict, ang_tol_relax=ang_tol_relax,
#         w1_bond_strict=getattr(inf_cfg, "w1_bond_strict_A", 0.007),
#         w1_bond_relax=getattr(inf_cfg, "w1_bond_relax_A", 0.010),
#         w1_angle_strict=np.deg2rad(getattr(inf_cfg, "w1_angle_strict_deg", 6.0)),
#         w1_angle_relax=np.deg2rad(getattr(inf_cfg, "w1_angle_relax_deg", 9.0)),
#         min_dist_hard_floor=getattr(inf_cfg, "min_dist_hard_floor_A", 0.09),
#         min_dist_5pct_strict=getattr(inf_cfg, "min_dist_5pct_strict_A", 0.19),
#         min_dist_5pct_relax=getattr(inf_cfg, "min_dist_5pct_relax_A", 0.17),
#         units="nanometer",
#     )

## Added by Praveen on 1/2/2026
def extract_eq_bonds_angles(cfg, inf_cfg) -> EqMetrics:
        
    if cfg.sample.seq == 'AA':
        pdb = os.path.join(cfg.data.path, f"{inf_cfg.refpdbname}.pdb")
        prmtop = os.path.join(cfg.data.path, f"{inf_cfg.refprmtopname}.prmtop")

    else:
        pdb = os.path.join(cfg.data.path, cfg.sample.seq, f"{inf_cfg.refpdbname}.pdb")
        prmtop = os.path.join(cfg.data.path, cfg.sample.seq, f"{inf_cfg.refprmtopname}.prmtop")

    
    parm = pmd.load_file(prmtop, xyz=pdb)  # PDB coords in Å
    if parm.coordinates is None:
        raise ValueError("No coordinates in ParmEd structure; pass xyz=pdb.")
    xyz_nm_full = np.asarray(parm.coordinates, dtype=float) / 10.0  # Å -> nm

    # --- flag ---
    ignore_h = bool(getattr(inf_cfg, "ignore_hydrogens", True))

    # mark hydrogens
    is_H = []
    for a in parm.atoms:
        z = getattr(a, "atomic_number", None)
        elm = getattr(a, "element", None)
        is_H.append((z == 1) or (elm == "H"))

    # keep mask + old->new map
    keep = [True if (not ignore_h or not is_H[i]) else False for i in range(len(parm.atoms))]
    old_to_new = {}
    new_to_old = []
    for i, k in enumerate(keep):
        if k:
            old_to_new[i] = len(new_to_old)
            new_to_old.append(i)

    # heavy-atom coords (if ignore_h), else full coords
    # NOTE: we don't need xyz_nm here directly, but your downstream arrays should
    # use the same filtering/reindexing for consistency.
    # xyz_nm = xyz_nm_full[new_to_old, :]  # uncomment if you need it here

    # helper for angle geometry (uses FULL coords to avoid bias from filtering)
    def _angle_geom(i, j, k):
        p1, p2, p3 = xyz_nm_full[i], xyz_nm_full[j], xyz_nm_full[k]
        v1, v2 = p1 - p2, p3 - p2
        n1 = np.linalg.norm(v1) + 1e-12
        n2 = np.linalg.norm(v2) + 1e-12
        c = float(np.dot(v1, v2) / (n1 * n2))
        return float(np.arccos(np.clip(c, -1.0, 1.0)))

    # ------------------------
    # Bonds: indices (reindexed) + r0 (nm)
    # ------------------------
    bonds_idx, r0_list = [], []
    for b in parm.bonds:
        i_old, j_old = b.atom1.idx, b.atom2.idx
        # skip if any atom filtered out
        if i_old not in old_to_new or j_old not in old_to_new:
            continue
        i_new, j_new = old_to_new[i_old], old_to_new[j_old]
        bonds_idx.append((i_new, j_new))
        if b.type is not None and getattr(b.type, "req", None) is not None:
            r0_list.append(float(b.type.req) / 10.0)  # Å->nm from FF
        else:
            # compute from FULL coords (Å->nm already in xyz_nm_full)
            r0_list.append(float(np.linalg.norm(xyz_nm_full[i_old] - xyz_nm_full[j_old])))

    bonds = np.array(bonds_idx, dtype=int)
    r0 = np.array(r0_list, dtype=float) if r0_list else np.zeros((0,), dtype=float)

    # ------------------------
    # Angles: indices (reindexed) + theta0 (rad)
    # ------------------------
    angles_idx, theta0_list = [], []
    for a in parm.angles:
        i_old, j_old, k_old = a.atom1.idx, a.atom2.idx, a.atom3.idx
        if (i_old not in old_to_new) or (j_old not in old_to_new) or (k_old not in old_to_new):
            continue
        i_new, j_new, k_new = old_to_new[i_old], old_to_new[j_old], old_to_new[k_old]
        angles_idx.append((i_new, j_new, k_new))
        if a.type is not None and getattr(a.type, "theteq", None) is not None:
            theta0_list.append(np.deg2rad(float(a.type.theteq)))
        else:
            theta0_list.append(_angle_geom(i_old, j_old, k_old))

    angles = np.array(angles_idx, dtype=int)
    theta0 = np.array(theta0_list, dtype=float) if theta0_list else np.zeros((0,), dtype=float)

    # ------------------------
    # Tolerances (keep your current units convention)
    # ------------------------
    bond_abs_strict = getattr(inf_cfg, "bond_abs_strict_A", 0.008)
    bond_rel_strict = getattr(inf_cfg, "bond_rel_strict", 0.08)
    bond_abs_relax  = getattr(inf_cfg, "bond_abs_relax_A", 0.012)
    bond_rel_relax  = getattr(inf_cfg, "bond_rel_relax", 0.12)

    ang_abs_strict = np.deg2rad(getattr(inf_cfg, "angle_abs_strict_deg", 8.0))
    ang_rel_strict = getattr(inf_cfg, "angle_rel_strict", 0.08)
    ang_abs_relax  = np.deg2rad(getattr(inf_cfg, "angle_abs_relax_deg", 12.0))
    ang_rel_relax  = getattr(inf_cfg, "angle_rel_relax", 0.12)

    bond_tol_strict = np.maximum(bond_abs_strict, bond_rel_strict * r0) if r0.size else np.zeros((0,))
    bond_tol_relax  = np.maximum(bond_abs_relax,  bond_rel_relax  * r0) if r0.size else np.zeros((0,))
    ang_tol_strict  = np.maximum(ang_abs_strict, ang_rel_strict * theta0) if theta0.size else np.zeros((0,))
    ang_tol_relax   = np.maximum(ang_abs_relax,  ang_rel_relax  * theta0) if theta0.size else np.zeros((0,))

    return EqMetrics(
        bonds=bonds, angles=angles, r0=r0, theta0=theta0,
        bond_tol_strict=bond_tol_strict, bond_tol_relax=bond_tol_relax,
        ang_tol_strict=ang_tol_strict, ang_tol_relax=ang_tol_relax,
        w1_bond_strict=getattr(inf_cfg, "w1_bond_strict_A", 0.007),
        w1_bond_relax=getattr(inf_cfg, "w1_bond_relax_A", 0.010),
        w1_angle_strict=np.deg2rad(getattr(inf_cfg, "w1_angle_strict_deg", 6.0)),
        w1_angle_relax=np.deg2rad(getattr(inf_cfg, "w1_angle_relax_deg", 9.0)),
        min_dist_hard_floor=getattr(inf_cfg, "min_dist_hard_floor_A", 0.09),
        min_dist_5pct_strict=getattr(inf_cfg, "min_dist_5pct_strict_A", 0.19),
        min_dist_5pct_relax=getattr(inf_cfg, "min_dist_5pct_relax_A", 0.17),
        units="nanometer",
    )


def frame_check(frame: np.ndarray, eq: EqMetrics) -> CheckReport:
    """
    Checks (strict/relaxed):
      - NaN/Inf
      - Bonds within r0 ± tol
      - Angles within θ0 ± tol
      - Clash sentinel: min and 5th-percentile inter-atomic distances
    """
    rep = CheckReport(ok=True, ok_relaxed=True)

    if not np.all(np.isfinite(frame)):
        rep.ok = rep.ok_relaxed = False
        rep.reasons.append("NaN/Inf detected")
        return rep

    # Bonds
    if eq.bonds.size:
        bi, bj = eq.bonds[:, 0], eq.bonds[:, 1]
        d = np.linalg.norm(frame[bi] - frame[bj], axis=1)
        dev = np.abs(d - eq.r0)
        n_b_strict = int(np.sum(dev > eq.bond_tol_strict))
        n_b_relax  = int(np.sum(dev > eq.bond_tol_relax))
        rep.metrics["bond_frac_bad_strict"] = n_b_strict / max(1, len(d))
        rep.metrics["bond_frac_bad_relax"]  = n_b_relax  / max(1, len(d))
        rep.metrics["bond_max_dev"] = float(np.max(dev)) if dev.size else 0.0
#         print('Max bond deviation: ', rep.metrics["bond_max_dev"])
        if n_b_strict > 2:
            rep.ok = False
            rep.reasons.append(f"{n_b_strict} bonds exceed strict tolerance")
        if n_b_relax > 0:
            rep.reasons.append(f"{n_b_relax} bonds exceed relaxed tolerance")
            rep.ok_relaxed = False

    # Angles
    if eq.angles.size:
        ai, aj, ak = eq.angles[:, 0], eq.angles[:, 1], eq.angles[:, 2]
        th = _angle_triplet(frame[ai], frame[aj], frame[ak])
        adev = np.abs(th - eq.theta0)
        n_a_strict = int(np.sum(adev > eq.ang_tol_strict))
        n_a_relax  = int(np.sum(adev > eq.ang_tol_relax))
        rep.metrics["angle_frac_bad_strict"] = n_a_strict / max(1, len(th))
        rep.metrics["angle_frac_bad_relax"]  = n_a_relax  / max(1, len(th))
        rep.metrics["angle_max_dev_deg"] = float(np.max(adev) * 180 / np.pi) if adev.size else 0.0
#         print('Max angle deviation: ', rep.metrics["angle_max_dev_deg"])
        if n_a_strict > 2:
            rep.ok = False
            rep.reasons.append(f"{n_a_strict} angles exceed strict tolerance")
        if n_a_relax > 0:
            rep.reasons.append(f"{n_a_relax} angles exceed relaxed tolerance")
            rep.ok_relaxed = False

    # Clash sentinel
#     dmin, d5 = _pairwise_min_and_p5(frame)
    dmin, d5 = _pairwise_min_and_p5(frame, eq)
    rep.metrics["min_interatomic"] = dmin
    rep.metrics["min_interatomic_5pct"] = d5

    if dmin < eq.min_dist_hard_floor:
        rep.ok = rep.ok_relaxed = False
        rep.reasons.append(f"Hard clash: min distance {dmin:.2f} nm")

    if d5 < eq.min_dist_5pct_strict:
        rep.ok = False
        rep.reasons.append(
            f"5th-percentile distance {d5:.2f} nm < strict {eq.min_dist_5pct_strict:.2f} nm"
        )
    if d5 < eq.min_dist_5pct_relax:
        rep.ok_relaxed = False
        rep.reasons.append(
            f"5th-percentile distance {d5:.2f} nm < relaxed {eq.min_dist_5pct_relaxed:.2f} nm"
        )

    return rep

def global_traj_check(traj: np.ndarray, eq: EqMetrics,
                      sample_size_bonds: int = 200,
                      sample_size_angles: int = 200) -> CheckReport:
    """
    Audits distributions across frames:
      - Wasserstein-1 of bond/angle distributions vs reference
      - Median of 5th-percentile inter-atomic distances (clash sentinel)
    """
    T, N, _ = traj.shape
    rep = CheckReport(ok=True, ok_relaxed=True)

    if not np.all(np.isfinite(traj)):
        rep.ok = rep.ok_relaxed = False
        rep.reasons.append("NaN/Inf present in trajectory")
        return rep

    rng = np.random.default_rng(12345)
    frames = np.arange(T) if T <= 500 else rng.choice(T, 500, replace=False)

    # Subsample bonds/angles for speed
    Nb = len(eq.bonds)
    Na = len(eq.angles)
    b_idx = np.arange(Nb) if Nb <= sample_size_bonds else rng.choice(Nb, sample_size_bonds, replace=False)
    a_idx = np.arange(Na) if Na <= sample_size_angles else rng.choice(Na, sample_size_angles, replace=False)

    # Gather distributions
    bvals, avals = [], []
    for t in frames:
        f = traj[t]
        if Nb:
            bi, bj = eq.bonds[b_idx, 0], eq.bonds[b_idx, 1]
            bvals.append(np.linalg.norm(f[bi] - f[bj], axis=1))
        if Na:
            ai, aj, ak = eq.angles[a_idx, 0], eq.angles[a_idx, 1], eq.angles[a_idx, 2]
            avals.append(_angle_triplet(f[ai], f[aj], f[ak]))
    if bvals:
        bvals = np.concatenate(bvals, axis=0)
        b_ref = np.repeat(eq.r0[b_idx], len(frames))
        W1_b = float(wasserstein_distance(bvals, b_ref))
        rep.metrics["W1_bond"] = W1_b
        if W1_b > eq.w1_bond_strict:
            rep.ok = False
            rep.reasons.append(f"Bond W1 {W1_b:.3f} > strict {eq.w1_bond_strict:.3f}")
        if W1_b > eq.w1_bond_relax:
            rep.ok_relaxed = False

    if avals:
        avals = np.concatenate(avals, axis=0)
        a_ref = np.repeat(eq.theta0[a_idx], len(frames))
        W1_a = float(wasserstein_distance(avals, a_ref))
        rep.metrics["W1_angle_rad"] = W1_a
        if W1_a > eq.w1_angle_strict:
            rep.ok = False
            rep.reasons.append(
                f"Angle W1 {np.rad2deg(W1_a):.2f}° > strict {np.rad2deg(eq.w1_angle_strict):.2f}°"
            )
        if W1_a > eq.w1_angle_relax:
            rep.ok_relaxed = False

    # Clash sentinel over a few frames
    p5_list = []
    K = min(50, len(frames))
    for t in frames[:K]:
#         _, p5 = _pairwise_min_and_p5(traj[t])
        _, p5 = _pairwise_min_and_p5(traj[t], eq)
        p5_list.append(p5)
    if p5_list:
        p5_med = float(np.median(p5_list))
        rep.metrics["min_dist_5pct_med"] = p5_med
        if p5_med < eq.min_dist_5pct_strict:
            rep.ok = False
            rep.reasons.append(
                f"5th-percentile distance median {p5_med:.2f} nm < strict {eq.min_dist_5pct_strict:.2f} nm"
            )
        if p5_med < eq.min_dist_5pct_relax:
            rep.ok_relaxed = False

    return rep

def score_trajs(traj_list: List[np.ndarray], eq: EqMetrics, thresholds) -> Tuple[np.ndarray, np.ndarray]:
    """
    Composite score per trajectory from global checks. Higher is better.
    Returns (last_frame_of_best, scores_array).
    """
    weights = getattr(thresholds, "weights", [2.0, 2.0, 1.0, 1.0, 1.0])  # bf, af, md5norm, -W1b, -W1a
    w1, w2, w3, w4, w5 = weights

    scores = []
    for traj in traj_list:
        rep = global_traj_check(traj, eq)
        bf = 1.0 - rep.metrics.get("bond_frac_bad_strict", 0.0)  # may be absent in global; default OK
        af = 1.0 - rep.metrics.get("angle_frac_bad_strict", 0.0)
        md5 = rep.metrics.get("min_dist_5pct_med", 0.0)
        md5_norm = np.clip(md5 / max(eq.min_dist_5pct_strict, 1e-6), 0.0, 1.0)
        W1b = rep.metrics.get("W1_bond", 0.0)
        W1a = rep.metrics.get("W1_angle_rad", 0.0)
                
        scores.append(w1 * bf + w2 * af + w3 * md5_norm - w4 * W1b - w5 * W1a)

    scores = np.asarray(scores, dtype=float)
    best_idx = int(np.argmax(scores))
    return traj_list[best_idx][-1], scores


def first_rejected_frame(traj: np.ndarray, eq: EqMetrics) -> Tuple[int, Optional[np.ndarray]]:
    """
    Binary search for last-accepted (strict) frame using frame_check.
    Returns (last_ok_index, last_ok_frame). If frame 0 fails, returns (-1, None).
    """
    T = traj.shape[0]
    rep0 = frame_check(traj[0], eq)
    if not rep0.ok:
        print(rep0.reasons)
        print('Very first frame failed frame check!')
        return -1, None

    lo, hi = 0, T - 1
    last_ok = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        rep = frame_check(traj[mid], eq)
        if rep.ok:
            last_ok = mid
            lo = mid + 1
        else:
            hi = mid - 1
    
    return last_ok, traj[last_ok]


# =========================
# Optional: tiny router
# =========================

def route_from_report(rep: CheckReport, mode: str = "DFS"):
    if rep.ok:
        print(f"[{mode}] Strict pass. Continue sampling.")
    elif rep.ok_relaxed:
        print(f"[{mode}] Relaxed pass. Continue with caution/backoff.")
    else:
        msg = ", ".join(rep.reasons[:3])
        print(f"[{mode}] Fail: {msg} ...")

def _quick_bond_rms_err(frame_N3: np.ndarray, eq, std) -> float:
        if eq.bonds.size == 0:
            return 0.0
        bi, bj = eq.bonds[:,0], eq.bonds[:,1]
        d = np.linalg.norm(frame_N3[bi] - frame_N3[bj], axis=1) * std
        return float(np.sqrt(np.mean((d - eq.r0)**2)))

    
### For one step prediction

## Gets a score for a frame
def report_score(rep: "CheckReport") -> float:
    # Simple score: strict fractions + max dev + clash signals
    m = rep.metrics
    score = 0.0
    score += 10.0 * float(m.get("bond_frac_bad_strict", 0.0))
    score += 10.0 * float(m.get("angle_frac_bad_strict", 0.0))
    score += 2.0  * float(m.get("bond_max_dev", 0.0))          # nm
    score += 0.05 * float(m.get("angle_max_dev_deg", 0.0))     # deg

    # Reward non-clashy configs implicitly: penalize very small distances
    dmin = float(m.get("min_interatomic", 1e9))
    d5   = float(m.get("min_interatomic_5pct", 1e9))
    if dmin < 0.12:
        score += (0.12 - dmin) ** 2 * 200.0
    if d5 < 0.20:
        score += (0.20 - d5) ** 2 * 50.0

    if not rep.ok:
        score += 5.0
    return float(score)

### Verifies frame, creates a mask, computes score
def verify_frames_batch(xpred_BN3: np.ndarray, eq: "EqMetrics", inf_cfg):
    """
    Returns:
      pass_mask: (B,) bool
      score:     (B,) float  (lower is better)
    """
    B = xpred_BN3.shape[0]
    xpred_BN3_phys = [ _to_phys(xpred_BN3[b], inf_cfg) for b in range(B) ]
    
    pass_mask = np.zeros(B, dtype=bool)
    score = np.zeros(B, dtype=float)

    for i in range(B):
        rep = frame_check(xpred_BN3_phys[i], eq)
        pass_mask[i] = bool(rep.ok)        # strict
        score[i] = report_score(rep)

    return pass_mask, score

