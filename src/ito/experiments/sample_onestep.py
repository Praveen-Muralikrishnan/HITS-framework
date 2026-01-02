import json
import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
sys.path.insert(0, project_root)
import numpy as np
from tqdm import tqdm
import hydra
from hydra.utils import instantiate
from hydra.utils import get_class
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset
from data.utils import batch_to_numpy, build_ordering
import torch

from bench_logger import timed, append_sample_inference_row

# --- Import your inference helpers ---
from inf_utils import (
    set_batch_positions,
    _stack_traj,
    _append_and_clip,
    _choose_resume_from_chunk_single,
    _choose_resume_from_chunk_batch,
    extract_eq_bonds_angles,
    global_traj_check,
    frame_check,
    first_rejected_frame,
    score_trajs,
    route_from_report,
    CheckReport,
    _quick_bond_rms_err,
)

@hydra.main(config_path="../configs", config_name="base_4AA_inf", version_base=None)
def main(cfg: DictConfig):

    ## -------- Initializing variables --------
    sample_cfg, data_cfg = cfg.sample, cfg.data
    ode_steps = int(sample_cfg.ode_steps)

    # -------- Data & model --------
    dataset = instantiate(cfg.data, _convert_="all")
##     Randomly sample ~100k points from dataset
#     n_eval = int(getattr(sample_cfg, "n_eval", 100000))
#     rng = np.random.default_rng(seed=getattr(sample_cfg, "seed", 0))
#     N = len(dataset)
#     n_eval = min(n_eval, N)

#     indices = rng.choice(N, size=n_eval, replace=False)
#     dataset = Subset(dataset, indices)
#     dataset = Subset(dataset, range(100))

    loader = DataLoader(
        dataset,
        batch_size=int(sample_cfg.samples),
        shuffle=False,
        drop_last=False,
    )
#     batch_dict = next(iter(loader))
#     batch = batch_dict["batch_0"]              # initial condition at t=0 for emulator
    model = instantiate(sample_cfg.model_loader, _convert_="all")
    
    # -------- One-step sampling (no autoregressive loop) --------
    x0_all = []
    xpred_all = []
        # --- Timing the full while-loop ---
    with timed() as t:
        with torch.no_grad():
            for batch_dict in tqdm(loader, desc="One-step batches", ncols=100):
                batch0 = batch_dict["batch_0"]
                # If your model is on GPU, move batch0 appropriately (depends on your PyG setup)
                # batch0 = batch0.to(device)

                x0 = batch_to_numpy(batch0)  # (B, N, 3)

                batch1 = model.sample(batch0, ode_steps=ode_steps)  # SINGLE STEP
                xpred = batch_to_numpy(batch1)  # (B, N, 3)

                x0_all.append(x0)
                xpred_all.append(xpred)

    elapsed = t()
    
    x0_all = np.concatenate(x0_all, axis=0)       # (n_total, N, 3)
    xpred_all = np.concatenate(xpred_all, axis=0) # (n_total, N, 3)

    samples_dir = os.path.join(sample_cfg.root, sample_cfg.checkpoint_dir)
    os.makedirs(samples_dir, exist_ok=True)

    pairs_path = os.path.join(samples_dir, f"{sample_cfg.traj_name}_onestep_pairs.npz")
    pred_path  = os.path.join(samples_dir, f"{sample_cfg.traj_name}_onestep_pred.npy")

    np.savez(pairs_path, x0=x0_all, x_pred=xpred_all)
    np.save(pred_path, xpred_all)

if __name__ == "__main__":
    main()
