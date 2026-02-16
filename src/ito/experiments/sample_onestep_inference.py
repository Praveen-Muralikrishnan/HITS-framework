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
    report_score,
    verify_frames_batch,
)

### To retry only for failed predictions
from torch_geometric.data import Batch

def batch_select_graphs(batch0: Batch, graph_idx: np.ndarray) -> Batch:
    data_list = batch0.to_data_list()
    selected = [data_list[i] for i in graph_idx.tolist()]
    return Batch.from_data_list(selected)

### Main function
@hydra.main(config_path="../configs", config_name="base_4AA_inf", version_base=None)
def main(cfg: DictConfig):

    ## -------- Initializing variables --------
    sample_cfg, data_cfg, inf_cfg = cfg.sample, cfg.data, cfg.inference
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
#     dataset = Subset(dataset, range(100000))

    loader = DataLoader(
        dataset,
        batch_size=int(sample_cfg.samples),
        shuffle=False,
        drop_last=False,
    )
#     batch_dict = next(iter(loader))
#     batch = batch_dict["batch_0"]              # initial condition at t=0 for emulator
    model = instantiate(sample_cfg.model_loader, _convert_="all")
    
    # -------- Inference reference extraction (equilibrium metrics) --------
    eq = extract_eq_bonds_angles(cfg, inf_cfg)
    
    # -------- One-step sampling (no autoregressive loop) --------
    x0_all = []
    xpred_all = []
    max_retries = int(getattr(sample_cfg, "max_retries", 6))
    
        # --- Timing the full while-loop ---
    with timed() as t:
        with torch.no_grad():
            for batch_dict in tqdm(loader, desc="One-step batches + inference", ncols=100):
                batch0 = batch_dict["batch_0"]
                x0 = batch_to_numpy(batch0)  # (B, N, 3)
                B = x0.shape[0]
                
                    # Output buffer
                xpred_out = np.empty_like(x0)
                accepted = np.zeros(B, dtype=bool)

                # Best-so-far fallback (recommended)
                best_score = np.full(B, np.inf)
                best_pred  = np.empty_like(x0)

                pending = np.arange(B)

                for attempt in range(max_retries + 1):   # attempt=0 is the initial try
                    if pending.size == 0:
                        break

                    # Subset only pending graphs
                    sub0 = batch_select_graphs(batch0, pending)

                    # One-step proposal
                    sub1 = model.sample(sub0, ode_steps=ode_steps)
                    sub_pred = batch_to_numpy(sub1)  # (b, N, 3)

                    # Verify
                    pass_mask, score = verify_frames_batch(sub_pred, eq, inf_cfg)

                    # Update best fallback for these pending items
                    improved = score < best_score[pending]
                    if np.any(improved):
                        best_score[pending[improved]] = score[improved]
                        best_pred[pending[improved]]  = sub_pred[improved]

                    # Accept passing
                    good_local = np.where(pass_mask)[0]
                    if good_local.size > 0:
                        good_global = pending[good_local]
                        xpred_out[good_global] = sub_pred[good_local]
                        accepted[good_global] = True

                    # Continue only with failures
                    fail_local = np.where(~pass_mask)[0]
                    pending = pending[fail_local]
                
                n_ok = int(np.sum(accepted))

                # Fill any still-failing with best observed candidate
                if np.any(~accepted):
                    fail_global = np.where(~accepted)[0]
                    xpred_out[fail_global] = best_pred[fail_global]
                    print(f"[onestep-inf] accepted {n_ok}/{B} ({100*n_ok/B:.1f}%) even after {max_retries} retries")

                    
                x0_all.append(x0)
                xpred_all.append(xpred_out)
                
                #######################################################################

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
