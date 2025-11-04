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
# from deeptime import decomposition
import hydra
from omegaconf import DictConfig
# from omegaconf import OmegaConf
# from hydra.utils import instantiate
# from hydra.utils import get_class
# from matplotlib.backends.backend_pdf import PdfPages
# from itertools import combinations
from scipy.stats import wasserstein_distance
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Union


@hydra.main(config_path="../configs", config_name="base", version_base=None)
def main(cfg: DictConfig):
    analyse_cfg = cfg.analysis
    inf_cfg = cfg.inference

    traj_path = cfg.input.traj_path
    traj = get_unscaled_trajs(traj_path, analyse_cfg.std, getattr(analyse_cfg, "mean", None))
    num_atoms = analyse_cfg.atoms_per_mol

    # Normalize shapes
    if traj.ndim == 3 and traj.shape[1:] == (num_atoms, 3):
        traj_list = [traj]                         # [(T,N,3)]
    elif traj.ndim == 4 and traj.shape[2:] == (num_atoms, 3):
        traj_list = [traj[b] for b in range(traj.shape[0])]
    else:
        raise ValueError(f"Unexpected traj shape {traj.shape}")

    ref_pdb = os.path.join(cfg.data.root, f"{cfg.data.pdbname}.pdb")
    ref_prmtop = os.path.join(cfg.data.root, f"{cfg.data.pdbname}.prmtop")

    eq = extract_eq_bonds_angles(ref_pdb, ref_prmtop, inf_cfg)

    if inf_cfg.type == "BoN":
        best_last_frame, goodness = score_trajs(traj_list, eq, inf_cfg.thresholds)
        if np.max(goodness) < inf_cfg.min_threshold:
            print("All sampled trajectories are below threshold; resample or relax thresholds.")
            return
        rep = frame_check(best_last_frame, eq)
        route_from_report(rep, mode="BoN")

    elif inf_cfg.type == "DFS":
        # Here DFS means: try to accept whole traj quickly; if fail, binary search last-OK
        rep = global_traj_check(traj_list[0], eq)
        if rep.ok:
            print("Global traj check passed (strict). Continue sampling.")
        elif rep.ok_relaxed:
            print("Global check passed relaxed. Continue with caution/backoff.")
        else:
            print("Global check failed. Locating last-accepted frame...")
            frame_idx, last_ok = first_rejected_frame(traj_list[0], eq)
            print(f"Last accepted frame: {frame_idx}. Restarting sampling from this frame.")
    else:
        raise ValueError(f"Unknown inference type: {inf_cfg.type}")
        
            
            
        
    
    
    
        
    



