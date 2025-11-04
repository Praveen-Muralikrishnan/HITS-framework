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
from deeptime import decomposition
from data.utils import (
    get_ala2_top,
)
import hydra
from omegaconf import DictConfig
from omegaconf import OmegaConf
from hydra.utils import instantiate
from hydra.utils import get_class
from matplotlib.backends.backend_pdf import PdfPages
from typing import List, Union
from itertools import combinations
from scipy.stats import wasserstein_distance

def get_unscaled_trajs(traj, std):
    traj_npy = np.load(traj)
    traj_npy = traj_npy*std
    return traj_npy

def extract_eq_bonds_angles(pdb, prmtop):
    
    ## Extract all the equiibrium bonds and angles for the molecule
    
    return eq_metrics

def global_traj_check(traj_npy, eq_metrics, bond_tol = 0.01, angle_tol = 10):
    
    ## Check overall distributions of bonds and angles of the trajectory
    
    return strict_check, relaxed_check ## Boolean (true or false). Can also be a score in case of multiple traj.

def frame_check(frame, eq_metrics, bond_tol = 0.01, angle_tol = 10):
    
    ## Check the bonds and angles in this frame is within the equilibrium +- tolerance criteria (strict and relaxed)
    
    return strict_check, relaxed_check

def score_trajs(traj_npy_list, eq_metrics, bond_tol = 0.01, angle_tol = 10):
    
    ## Get a score metric that represents the goodness of the trajectories. For best-of-N inference technique.
    
    return best_traj_last_frame, goodness_list

def first_rejected_frame(traj_npy, eq_metrics, bond_tol = 0.01, angle_tol = 10):
    
    ## Find the first frame that violates from the threshold. For DFS inference technique.

    return frame_num, last_accepted_frame

@hydra.main(config_path="../configs", config_name="base", version_base=None)
def main(traj, cfg: DictConfig):
    
    analyse_cfg = cfg.analysis
    inf_cfg = cfg.inference
    
    traj_npy = get_unscaled_trajs(traj, analyse_cfg.std)
    num_atoms = analyse_cfg.atoms_per_mol
    traj_npy_list = []
    
    if traj_npy of shape (num_frames, num_atoms, 3):
        continue as a single traj DFS search
        
    else if traj_npy of shape (num_traj, num_frames, num_atoms, 3):
        convert traj_npy to traj_npy_list with each list element as (num_frames, num_atoms, 3)
        
    path = '.'
    ref_pdb = os.path.join(path, f"{cfg.data.pdbname}.pdb")
    ref_prmtop = os.path.join(path, f"{cfg.data.pdbname}.prmtop")
    
    eq_metrics = extract_eq_bonds_angles(ref_pdb, ref_prmtop)
    
    if inf_cfg.type == 'BoN':
        
        best_traj_last_frame, goodness_list = score_trajs(traj_npy_list, eq_metrics)
        
        if max(goodness_list) < min_threshold:
            print('All sampled trajs are bad.....')
        else:
            continue
        
        strict_check, relaxed_check = frame_check(best_traj_last_frame)
        if strict_check is True:
            print('The last frame of chosen traj is good. Fit to continue sampling')
        else if relaxed_check is True:
            print('Last frame did not pass strict check but passes relaxed check. Continue sampling based on user..')
        else:        
            print('Last frame is unphysical. Resample from model or reduce sampled steps...')
            
    if inf_cfg.type == 'DFS':
        
        strict_check, relaxed_check = global_traj_check(traj_npy, eq_metrics)
        
        if strict_check is True:
            print('Global traj check satisfied. Continue sampling...')
        else if relaxed_check is True:
            print('Last frame did not pass strict check but passes relaxed check. Continue sampling based on user..')
        else:
            print('Last frame is unphysical. Finding last physical frame...')
            frame_num, last_accepted_frame = first_rejected_frame(traj_npy, eq_metrics)
            print(f'Last accepted frame is {frame_num}. Restarting sampling from that frame...')
            
        
            
            
        
    
    
    
        
    



