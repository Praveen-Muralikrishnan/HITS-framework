import os
import numpy as np
import torch
from torch.utils import data
from itertools import combinations
import mdtraj as md
import mdshare
import parmed as pmd
# from hypergraph_ito import utils

from data.utils import (
    get_ala2_trajs,
    get_trajs,
    features_from_prmtop,
    get_incidence_matrix,
    get_cond_batch_solo,
    get_cond_batch_pair,
    get_cond_batch,
    get_atom_numbers,
#     build_prmtop_to_pdb_map
    build_ordering
)
import json


class StochasticLaggedDataset(data.Dataset):
# --- in StochasticLaggedDataset.__init__ signature ---
    def __init__(self, train_seq, max_lag, fixed_lag=False, n_samples=None,
                 distinguish=True, scale=False, path=None, runs=None, pdbname=None, xtcname=None, interval=None, ignore_hydrogens=None, include=None):

        self.max_lag = max_lag
        self.fixed_lag = fixed_lag
        self.samples = n_samples
        self.include = include or {"node": True, "bond": True, "angle": True, "dihedral": True, "nonbond": True}
        self.atom_numbers = []
        self.data = []  # List of trajectory data, one list per molecule
        self.node_features = []
        self.hyperedge_features = []
        self.incidence_matrices = []
        self.lags = []
        self.data0_idx = []  # List of index arrays, one for each molecule
        self.atom_numbers = []
        all_node_features = []
        all_bond_features = []
        all_nonbond_features = []
        all_angle_features = []
        all_dihedral_features = []
        per_molecule_features = []

        for seq in train_seq:
            # choose pdbpath from config if provided
            pdbpath = f"{path}/{seq}"
            
            prmtop_file = f"{pdbpath}/{seq}.prmtop"
            if pdbname:
                pdb_file = f"{pdbpath}/{pdbname}.pdb"
            else:
                pdb_file = f"{pdbpath}/{seq}.pdb"
            # Build mapping
#             pdb2prm = build_prmtop_to_pdb_map(prmtop_file, pdb_file)
            ordering = build_ordering(prmtop_file, pdb_file)  # PDB → PRMTOP full indices (heavy-only)

            parm = pmd.load_file(f"{pdbpath}/{seq}.prmtop")

            # feature extraction
#             node_tensors, bond_tensors, nonbond_tensors, angle_tensors, dihedral_tensors, names = features_from_prmtop(parm, include, ignore_hydrogens=True)
#             incidence_matrix = get_incidence_matrix(parm, ignore_hydrogens=True, include_nonbond=self.include.get("nonbond", True))
            
            node_tensors, bond_tensors, nonbond_tensors, angle_tensors, dihedral_tensors, names = features_from_prmtop(parm, self.include, ignore_hydrogens=ignore_hydrogens, ordering=ordering)

            incidence_matrix = get_incidence_matrix(parm, ignore_hydrogens=ignore_hydrogens, include_nonbond=self.include.get("nonbond", True), ordering=ordering)
            
            atom_numbers = get_atom_numbers(parm, ordering=ordering, ignore_hydrogens=ignore_hydrogens, distinguish=distinguish)                        
            self.atom_numbers.append(atom_numbers)

            # Append features to global lists for normalization
            all_node_features.append(node_tensors)
            all_bond_features.append(bond_tensors)
            all_nonbond_features.append(nonbond_tensors)
            all_angle_features.append(angle_tensors)
            all_dihedral_features.append(dihedral_tensors)

            # stash raw feature blocks exactly as you do now...
            per_molecule_features.append({
                "node_features": node_tensors,
                "bond_features": bond_tensors,
                "nonbond_features": nonbond_tensors,
                "angle_features": angle_tensors,
                "dihedral_features": dihedral_tensors,
                "incidence_matrix": incidence_matrix,
            })
            
            # Load trajectory data
#             traj, std = get_trajs(seq, pdbpath, scale, interval=10)
            traj, std = get_trajs(seq, pdbname, xtcname, runs, pdbpath, scale, interval)
            self.data.append(traj)  # Store trajectory for this molecule
            len_sample_per_traj = len(traj) - max_lag

            # Create indices for this molecule
            molecule_indices = np.arange(len_sample_per_traj)
            self.data0_idx.append(molecule_indices)
        
        # Flatten lags for all molecules
        self.lags = self._generate_lags()
        
        # Concatenate features across all molecules
        all_node_features = torch.cat(all_node_features, dim=0)
        all_bond_features = torch.cat(all_bond_features, dim=0)
        all_nonbond_features = torch.cat(all_nonbond_features, dim=0)
        all_angle_features = torch.cat(all_angle_features, dim=0)
        all_dihedral_features = torch.cat(all_dihedral_features, dim=0)

        # Compute global mean and standard deviation for normalization
        global_stats = {
            "node_features": (all_node_features.mean(dim=0, keepdim=True), all_node_features.std(dim=0, keepdim=True) + 1e-8),
            "bond_features": (all_bond_features.mean(dim=0, keepdim=True), all_bond_features.std(dim=0, keepdim=True) + 1e-8),
            "nonbond_features": (all_nonbond_features.mean(dim=0, keepdim=True), all_nonbond_features.std(dim=0, keepdim=True) + 1e-8),
            "angle_features": (all_angle_features.mean(dim=0, keepdim=True), all_angle_features.std(dim=0, keepdim=True) + 1e-8),
            "dihedral_features": (all_dihedral_features.mean(dim=0, keepdim=True), all_dihedral_features.std(dim=0, keepdim=True) + 1e-8),
            "traj_scale_std": (std, None),
        }

        # after you compute global_stats, normalize per molecule:
        for features in per_molecule_features:
            normalized_node_features   = (features["node_features"]  - global_stats["node_features"][0])  / global_stats["node_features"][1]
            normalized_bond_features   = (features["bond_features"]  - global_stats["bond_features"][0])  / global_stats["bond_features"][1]
            normalized_nonbond_features= (features["nonbond_features"]-global_stats["nonbond_features"][0])/ global_stats["nonbond_features"][1]
            normalized_angle_features  = (features["angle_features"] - global_stats["angle_features"][0]) / global_stats["angle_features"][1]
            normalized_dihedral_features=(features["dihedral_features"]-global_stats["dihedral_features"][0])/ global_stats["dihedral_features"][1]

            # NEW: respect include flags when forming hyperedge features
            pieces = []
            if self.include.get("bond", True):     pieces.append(normalized_bond_features)
            if self.include.get("nonbond", True):  pieces.append(normalized_nonbond_features)
            if self.include.get("angle", True):    pieces.append(normalized_angle_features)
            if self.include.get("dihedral", True): pieces.append(normalized_dihedral_features)
            normalized_hyperedge_features = torch.cat(pieces, dim=0)

            self.node_features.append(normalized_node_features)
            self.hyperedge_features.append(normalized_hyperedge_features)
            self.incidence_matrices.append(features["incidence_matrix"])
            
        # Save global statistics for test-time normalization
        torch.save(global_stats, "normalization_params.pt")
        # Specify a directory to save the normalization parameters
        save_dir = "./saved_params"
        os.makedirs(save_dir, exist_ok=True)
        
        ## Modified by Praveen on 09/22/2025
        json_stats = {}
        for feature, (mu, sd) in global_stats.items():
            mu_val = mu.tolist() if isinstance(mu, torch.Tensor) else mu
            sd_val = sd.tolist() if (sd is not None and isinstance(sd, torch.Tensor)) else (sd if sd is not None else None)
            json_stats[feature] = {"mean": mu_val, "std": sd_val}

#         # Convert tensors to lists for JSON serialization
#         json_stats = {
#             feature: {
#                 "mean": global_stats[feature][0].tolist(),  # Convert tensor to list
#                 "std": global_stats[feature][1].tolist() if global_stats[feature][1] is not None else None # Convert tensor to list
#             }
#             for feature in global_stats
#         }
        # Save as JSON
        json_path = os.path.join(save_dir, "normalization_params.json")
        with open(json_path, "w") as f:
            json.dump(json_stats, f, indent=4)
        
        last = per_molecule_features[-1]
        print('Number of bonds, nonbonds, angles and dihedrals: ', last["bond_features"].shape[0],
              last["nonbond_features"].shape[0],
              last["angle_features"].shape[0],
              last["dihedral_features"].shape[0])
        print(f"Normalization parameters saved to: {json_path}")
        
    def _generate_lags(self):
        """Generate lag values for the dataset."""
        lags = []
        for indices in self.data0_idx:
            for _ in indices:
                if self.fixed_lag:
                    lags.append(self.max_lag)
                else:
                    log_lag = np.random.uniform(0, np.log(self.max_lag))
                    lags.append(int(np.floor(np.exp(log_lag))))
        return lags


    def __len__(self):
        return sum(len(indices) for indices in self.data0_idx)

    def __getitem__(self, idx):
        log_lag = np.random.uniform(0, np.log(self.max_lag))
        lag = int(np.floor(np.exp(log_lag)))

        if self.fixed_lag:
            lag = self.max_lag

        data0_idx = self.data0_idx[idx]
        data0 = self.data[data0_idx]
        datat = self.data[data0_idx + lag]

        return self.process(data0, datat, lag)

    def process(self, x0, xt, t):
        raise NotImplementedError

class MoleculeDataset(StochasticLaggedDataset):
    def __init__(
        self,
        train_seq,
        max_lag,
        distinguish: bool = True,
        scale: bool = False,
        fixed_lag: bool = False,
        path: str | None = None,
        runs = None,
        pdbname = None, 
        xtcname = None, 
        interval = None, 
        ignore_hydrogens: bool = None,
        rot_train: bool = False,
        include: dict | None = None,
        return_pair: bool = False,
        atom_numbers_only: bool = False,
        **kwargs,                   # absorb any future extras

    ):
        self.include = include or {
            "node": True, "bond": True, "angle": True,
            "dihedral": True, "nonbond": True
        }
        self.return_pair = bool(return_pair)
        self.rot_train   = bool(rot_train)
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
            include=include,
        )

    def process(self, molecule_idx, data_idx, lag):
        data_0 = self.data[molecule_idx][data_idx]
        data_t = self.data[molecule_idx][data_idx + lag]
        
        if self.atom_numbers_only is True:
            atm_num = self.atom_numbers[molecule_idx].long()
#             atm_num = torch.tensor([7,6,6,8,6,7,6,6,8,6,7,6,6,8,6,6,8,8,7,6,6,8,6,6,6,6,6,6,6,8,8], dtype=torch.long)
#             print(atm_num)
            batch_0 = get_cond_batch(atm_num, data_0, lag)
            batch_t = get_cond_batch(atm_num, data_t, lag)
            
            return {"batch_0": batch_0, "batch_t": batch_t}
            
        else:
            if self.return_pair:
                batch_0 = get_cond_batch_pair(
                    self.node_features[molecule_idx], self.hyperedge_features[molecule_idx],
                    self.incidence_matrices[molecule_idx], data_0, lag, self.rot_train
                )
                batch_t = get_cond_batch_pair(
                    self.node_features[molecule_idx], self.hyperedge_features[molecule_idx],
                    self.incidence_matrices[molecule_idx], data_t, lag, self.rot_train
                )

                return {"batch_0": batch_0, "batch_t": batch_t}
            else:
                batch = get_cond_batch_solo(
                    self.node_features[molecule_idx], self.hyperedge_features[molecule_idx],
                    self.incidence_matrices[molecule_idx], data_0, lag, data_t, self.rot_train
                )
                return batch

    def __getitem__(self, idx):
        total_samples = 0
        for molecule_idx, indices in enumerate(self.data0_idx):
            if idx < total_samples + len(indices):
                data_idx = idx - total_samples
                lag = self.lags[idx]
                return self.process(molecule_idx, data_idx, lag)
            total_samples += len(indices)
        raise IndexError("Index out of range.")
