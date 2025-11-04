from __future__ import annotations

import os
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
from torch.utils import data
import parmed as pmd

from data.utils import (
    get_trajs,
    features_from_prmtop,
    get_incidence_matrix,
    get_cond_batch_solo,
    get_cond_batch_pair,
    get_cond_batch,
    get_atom_numbers,
    build_ordering,
)

class StochasticLaggedDataset(data.Dataset):
    """
    Base dataset for log-uniform (or fixed) lag sampling across *multiple* molecules.
    Child classes must implement `process(molecule_idx, data_idx, lag)` and typically override `__getitem__`.
    """

    def __init__(
        self,
        train_seq: List[str],
        max_lag: int,
        fixed_lag: bool = False,
        n_samples: Optional[int] = None,
        distinguish: bool = True,
        scale: bool = False,
        path: Optional[str] = None,
        runs: Optional[List[int]] = None,
        pdbname: Optional[str] = None,
        xtcname: Optional[str] = None,
        interval: Optional[int] = None,
        ignore_hydrogens: Optional[bool] = None,
        include: Optional[dict] = None,
        *,
        normalization_dir: str = "./saved_params",
        processed_cache: Optional[str] = None,  # .pkl cache for features/incidence/stats
        load_processed: bool = False,
        save_processed: bool = False,
        rng_seed: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        train_seq : list of molecule identifiers (e.g., peptide codes)
        max_lag  : maximum lag (inclusive upper bound for log-uniform sampling)
        fixed_lag: if True, always use `max_lag`; else sample log-uniform in [1, max_lag]
        include  : dict of include flags for feature blocks
        normalization_dir : where JSON/PT stats are stored (optional)
        processed_cache   : path to a pickle with precomputed per-molecule features/incidence/stats
        load_processed/save_processed : toggle loading/saving the cache
        rng_seed : optional seed for reproducible lag sampling
        """
        super().__init__()

        self.max_lag = int(max_lag)
        self.fixed_lag = bool(fixed_lag)
        self.samples = n_samples
        self.include = IncludeFlags.from_dict(include).as_dict()

        self._rng = np.random.default_rng(rng_seed)
        self._norm_dir = Path(normalization_dir)
        self._norm_dir.mkdir(parents=True, exist_ok=True)

        self._cache_path = Path(processed_cache) if processed_cache else None
        self._load_processed = bool(load_processed) and (self._cache_path is not None)
        self._save_processed = bool(save_processed) and (self._cache_path is not None)

        # Per-molecule containers
        self.data: List[torch.Tensor] = []                 # [Ti, N, 3] per molecule (already loaded via get_trajs)
        self.data0_idx: List[np.ndarray] = []              # start-frame indices per molecule
        self.node_features: List[torch.Tensor] = []        # normalized node features (per molecule)
        self.hyperedge_features: List[torch.Tensor] = []   # normalized hyperedge features (per molecule)
        self.incidence_matrices: List[torch.Tensor] = []   # incidence matrices (per molecule)
        self.atom_numbers: List[torch.Tensor] = []         # atomic numbers per molecule

        # For lag lookup in child __getitem__
        self.lags: List[int] = []
            
        # --- possibly load preprocessed cache
        if self._load_processed and self._cache_path.exists():
            self._load_cache_and_trajs(
                train_seq, path, pdbname, xtcname, runs, scale, interval,
                distinguish, ignore_hydrogens
            )
            return

        # --- otherwise, compute from scratch
        all_node, all_bond, all_nonbond, all_angle, all_dihedral = [], [], [], [], []
        per_mol_blocks: List[dict] = []

        for seq in train_seq:
            pdbpath = f"{path}/{seq}" if path else seq
            prmtop_file = f"{pdbpath}/{seq}.prmtop"
            pdb_file = f"{pdbpath}/{pdbname}.pdb" if pdbname else f"{pdbpath}/{seq}.pdb"

            # Deterministic PDB→PRMTOP ordering (so features and coords align)
            ordering = build_ordering(prmtop_file, pdb_file)

            parm: pmd.Structure = pmd.load_file(prmtop_file)

            node_t, bond_t, nonbond_t, angle_t, dihedral_t, _ = features_from_prmtop(
                parm, self.include, ignore_hydrogens=ignore_hydrogens, ordering=ordering
            )
            incidence = get_incidence_matrix(
                parm, ignore_hydrogens=ignore_hydrogens, include_nonbond=self.include.get("nonbond", True), ordering=ordering
            )
            atom_nums = get_atom_numbers(parm, ordering=ordering, ignore_hydrogens=ignore_hydrogens, distinguish=distinguish)

            self.atom_numbers.append(atom_nums)

            # stash to compute global stats later
            all_node.append(node_t)
            all_bond.append(bond_t)
            all_nonbond.append(nonbond_t)
            all_angle.append(angle_t)
            all_dihedral.append(dihedral_t)

            per_mol_blocks.append(
                dict(
                    node=node_t,
                    bond=bond_t,
                    nonbond=nonbond_t,
                    angle=angle_t,
                    dihedral=dihedral_t,
                    incidence=incidence,
                )
            )

            # Trajectory: list/array of frames for this molecule
            traj, traj_std = get_trajs(seq, pdbname, xtcname, runs, pdbpath, scale, interval)
            self.data.append(traj)
            self.data0_idx.append(np.arange(len(traj) - self.max_lag, dtype=int))

        # lag table (per-sample) — log-uniform unless fixed
        self.lags = self._generate_lags()

        # --- global stats across molecules ---
        node_cat = _concat_features_across_molecules(all_node)
        bond_cat = _concat_features_across_molecules(all_bond)
        nnb_cat  = _concat_features_across_molecules(all_nonbond)
        ang_cat  = _concat_features_across_molecules(all_angle)
        dih_cat  = _concat_features_across_molecules(all_dihedral)

        node_mu, node_sd = _compute_mu_sigma(node_cat)
        bond_mu, bond_sd = _compute_mu_sigma(bond_cat)
        nnb_mu,  nnb_sd  = _compute_mu_sigma(nnb_cat)
        ang_mu,  ang_sd  = _compute_mu_sigma(ang_cat)
        dih_mu,  dih_sd  = _compute_mu_sigma(dih_cat)

        global_stats = {
            "node": (node_mu, node_sd),
            "bond": (bond_mu, bond_sd),
            "nonbond": (nnb_mu, nnb_sd),
            "angle": (ang_mu, ang_sd),
            "dihedral": (dih_mu, dih_sd),
            # For completeness; if you want to persist trajectory scale/std add here
            "traj_scale_std": (traj_std, None),
        }

        # --- per-molecule normalization & packing ---
        for blocks in per_mol_blocks:
            node_n = _normalize(blocks["node"], *global_stats["node"])
            bond_n = _normalize(blocks["bond"], *global_stats["bond"])
            nnb_n  = _normalize(blocks["nonbond"], *global_stats["nonbond"])
            ang_n  = _normalize(blocks["angle"], *global_stats["angle"])
            dih_n  = _normalize(blocks["dihedral"], *global_stats["dihedral"])

            # respect include flags for hyperedges
            pieces = []
            if self.include.get("bond", True):     pieces.append(bond_n)
            if self.include.get("nonbond", True):  pieces.append(nnb_n)
            if self.include.get("angle", True):    pieces.append(ang_n)
            if self.include.get("dihedral", True): pieces.append(dih_n)
            hyper_n = torch.cat(pieces, dim=0) if pieces else torch.empty(0)

            self.node_features.append(node_n)
            self.hyperedge_features.append(hyper_n)
            self.incidence_matrices.append(blocks["incidence"])

        # persist normalization JSON/PT
        self._save_normalization(global_stats)

        # optional processed cache (everything you need for fast reloads)
        if self._save_processed and self._cache_path is not None:
            self._save_cache(global_stats)

    # ---------- persistence helpers ----------
    def _save_normalization(self, stats: Dict[str, Tuple[torch.Tensor, torch.Tensor | None]]) -> None:
        # torch sidecar (optional use)
        torch.save(stats, str(self._norm_dir / "normalization_params.pt"))

        # json for human inspection
        json_stats: Dict[str, Dict[str, Any]] = {}
        for key, (mu, sd) in stats.items():
            mu_v = mu.tolist() if isinstance(mu, torch.Tensor) else mu
            sd_v = sd.tolist() if isinstance(sd, torch.Tensor) else (sd if sd is not None else None)
            json_stats[key] = {"mean": mu_v, "std": sd_v}

        with (self._norm_dir / "normalization_params.json").open("w") as f:
            json.dump(json_stats, f, indent=2)

    def _save_cache(self, stats: Dict[str, Tuple[torch.Tensor, torch.Tensor | None]]) -> None:
        payload = dict(
            include=self.include,
            data0_idx=self.data0_idx,
            lags=self.lags,
            atom_numbers=[x.tolist() for x in self.atom_numbers],
            # store tensors as lists to be safe; keeps pickle portable
            node_features=[t.tolist() for t in self.node_features],
            hyperedge_features=[t.tolist() for t in self.hyperedge_features],
            incidence_matrices=[t.tolist() for t in self.incidence_matrices],
            stats={k: (v[0].tolist() if isinstance(v[0], torch.Tensor) else v[0],
                       v[1].tolist() if isinstance(v[1], torch.Tensor) else v[1]) for k, v in stats.items()},
        )
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._cache_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _load_cache_and_trajs(
        self,
        train_seq: List[str],
        path: Optional[str],
        pdbname: Optional[str],
        xtcname: Optional[str],
        runs: Optional[List[int]],
        scale: bool,
        interval: Optional[int],
        distinguish: bool,
        ignore_hydrogens: Optional[bool],
    ) -> None:
        with self._cache_path.open("rb") as f:
            payload = pickle.load(f)

        self.include = payload["include"]
        self.data0_idx = [np.array(x, dtype=int) for x in payload["data0_idx"]]
        self.lags = payload["lags"]
        self.atom_numbers = [torch.tensor(x, dtype=torch.long) for x in payload["atom_numbers"]]
        self.node_features = [torch.tensor(x, dtype=torch.float32) for x in payload["node_features"]]
        self.hyperedge_features = [torch.tensor(x, dtype=torch.float32) for x in payload["hyperedge_features"]]
        self.incidence_matrices = [torch.tensor(x, dtype=torch.float32) for x in payload["incidence_matrices"]]

        # always (re)load trajectories from source (paths may change machines)
        for seq in train_seq:
            pdbpath = f"{path}/{seq}" if path else seq
            traj, _ = get_trajs(seq, pdbname, xtcname, runs, pdbpath, scale, interval)
            self.data.append(traj)

        # NOTE: normalization sidecars already exist (json/pt). If you want,
        # you can rehydrate stats here too from payload["stats"].

    # ---------- lag machinery ----------
    def _generate_lags(self) -> List[int]:
        """Per-sample lags aligned with flattened indexing (child uses them)."""
        lags: List[int] = []
        if self.fixed_lag:
            for idxs in self.data0_idx:
                lags.extend([self.max_lag] * len(idxs))
            return lags

        # log-uniform in [1, max_lag], integer floor
        for idxs in self.data0_idx:
            u = self._rng.uniform(0.0, np.log(self.max_lag), size=len(idxs))
            lags.extend(np.floor(np.exp(u)).astype(int).tolist())
        return lags

    # ---------- abstract-ish API ----------
    def __len__(self) -> int:
        return sum(len(indices) for indices in self.data0_idx)

    def __getitem__(self, idx: int):
        raise NotImplementedError("Child classes must implement __getitem__")

    def process(self, *args, **kwargs):
        raise NotImplementedError


class MoleculeDataset(StochasticLaggedDataset):
    """
    Concrete dataset that turns (x_0, x_t, t) and per-molecule features into model-ready batches.

    Flags
    -----
    return_pair       : if True, returns two separate batches (batch_0, batch_t)
    atom_numbers_only : if True, condition only on atomic numbers (no hyperedges/features)
    rot_train         : whether to apply rotation augmentation inside get_cond_batch* utils
    """

    def __init__(
        self,
        train_seq: List[str],
        max_lag: int,
        distinguish: bool = True,
        scale: bool = False,
        fixed_lag: bool = False,
        path: Optional[str] = None,
        runs: Optional[List[int]] = None,
        pdbname: Optional[str] = None,
        xtcname: Optional[str] = None,
        interval: Optional[int] = None,
        ignore_hydrogens: Optional[bool] = None,
        rot_train: bool = False,
        include: Optional[dict] = None,
        return_pair: bool = False,
        atom_numbers_only: bool = False,
        **kwargs,  # future-proof
    ):
        self.include = IncludeFlags.from_dict(include).as_dict()
        self.return_pair = bool(return_pair)
        self.rot_train = bool(rot_train)
        self.atom_numbers_only = bool(atom_numbers_only)

        super().__init__(
            train_seq=train_seq,
            max_lag=max_lag,
            fixed_lag=fixed_lag,
            n_samples=None,
            distinguish=distinguish,
            scale=scale,
            path=path,
            runs=runs,
            pdbname=pdbname,
            xtcname=xtcname,
            interval=interval,
            ignore_hydrogens=ignore_hydrogens,
            include=self.include,
            **kwargs,
        )

    # maps a flat idx → (molecule_idx, data_idx)
    def _locate(self, idx: int) -> Tuple[int, int]:
        total = 0
        for mol_idx, indices in enumerate(self.data0_idx):
            n = len(indices)
            if idx < total + n:
                return mol_idx, (idx - total)
            total += n
        raise IndexError("Index out of range")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        mol_idx, rel_idx = self._locate(idx)
        lag = self.lags[idx]
        data_idx = self.data0_idx[mol_idx][rel_idx]

        x0 = self.data[mol_idx][data_idx]
        xt = self.data[mol_idx][data_idx + lag]

        if self.atom_numbers_only:
            atm_num = self.atom_numbers[mol_idx].long()
            batch_0 = get_cond_batch(atm_num, x0, lag)
            batch_t = get_cond_batch(atm_num, xt, lag)
            return {"batch_0": batch_0, "batch_t": batch_t}

        if self.return_pair:
            batch_0 = get_cond_batch_pair(
                self.node_features[mol_idx],
                self.hyperedge_features[mol_idx],
                self.incidence_matrices[mol_idx],
                x0,
                lag,
                self.rot_train,
            )
            batch_t = get_cond_batch_pair(
                self.node_features[mol_idx],
                self.hyperedge_features[mol_idx],
                self.incidence_matrices[mol_idx],
                xt,
                lag,
                self.rot_train,
            )
            return {"batch_0": batch_0, "batch_t": batch_t}

        batch = get_cond_batch_solo(
            self.node_features[mol_idx],
            self.hyperedge_features[mol_idx],
            self.incidence_matrices[mol_idx],
            x0,
            lag,
            xt,
            self.rot_train,
        )
        return batch
    
@dataclass
class IncludeFlags:
    node: bool = True
    bond: bool = True
    angle: bool = True
    dihedral: bool = True
    nonbond: bool = True

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "IncludeFlags":
        d = d or {}
        return cls(**{k: d.get(k, getattr(cls, k)) for k in ["node", "bond", "angle", "dihedral", "nonbond"]})

    def as_dict(self) -> dict:
        return dict(node=self.node, bond=self.bond, angle=self.angle, dihedral=self.dihedral, nonbond=self.nonbond)


def _concat_features_across_molecules(blocks: List[torch.Tensor]) -> torch.Tensor:
    # All blocks must be [num_items, num_feats]
    return torch.cat(blocks, dim=0) if len(blocks) else torch.empty(0)


def _compute_mu_sigma(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = x.mean(dim=0, keepdim=True)
    sd = x.std(dim=0, keepdim=True) + 1e-8
    return mu, sd


def _normalize(x: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return (x - mu) / sd