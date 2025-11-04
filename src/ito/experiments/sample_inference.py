import json
import os
import sys
# Add the project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
# print(project_root)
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
)

@hydra.main(config_path="../configs", config_name="base_inf", version_base=None)
def main(cfg: DictConfig):
    print(f"[Hydra] cfg keys: {list(cfg.keys())}")
    print(f"[Hydra] Working directory: {os.getcwd()}")
    print(type(cfg))
    print(OmegaConf.to_yaml(cfg))

    sample_cfg = cfg.sample
    inf_cfg  = cfg.inference
    analyse_cfg = cfg.analysis

    # -------- Paths for saving --------
    samples_dir  = os.path.join(sample_cfg.root, sample_cfg.checkpoint_dir)
    samples_path = os.path.join(samples_dir, sample_cfg.traj_name)
    os.makedirs(samples_dir, exist_ok=True)

    # -------- Data & model --------
    dataset = instantiate(cfg.data, _convert_="all")
    dataset = Subset(dataset, range(100))
    loader = DataLoader(
        dataset,
        batch_size=int(sample_cfg.samples),
        shuffle=False,
        drop_last=True,
    )
    batch_dict = next(iter(loader))
    batch = batch_dict["batch_0"]              # initial condition at t=0 for emulator
    model = instantiate(sample_cfg.model_loader, _convert_="all")

    # -------- Inference reference (equilibrium metrics) --------
    pdbname = "alanine-dipeptide-nowater"
    prmtopname = "AA"
    ref_pdb    = os.path.join(cfg.data.path, f"{pdbname}.pdb")
    ref_prmtop = os.path.join(cfg.data.path, f"{prmtopname}.prmtop")
    eq = extract_eq_bonds_angles(ref_pdb, ref_prmtop, inf_cfg)
    
    # ensure your model frames (N_model) match prmtop atom count (N_top)
    N_model = batch_to_numpy(batch).shape[1]
    N_top   = int(eq.bonds.max()) + 1 if eq.bonds.size else N_model
    assert N_model == N_top, f"Model atoms ({N_model}) == PRMTOP indices need ({N_top})"


    # -------- Chunked sampling with inference --------
    total_steps  = int(sample_cfg.traj_length)           # e.g., 5000
    chunk_steps  = int(getattr(sample_cfg, "chunk_steps", 1000))  # e.g., 1000
    ode_steps    = int(sample_cfg.ode_steps)

    # Accumulator of accepted frames (each is (B,N,3))
    accepted_frames: list[np.ndarray] = []

    # Seed with initial frame
    cur_frame = batch_to_numpy(batch)    # (B, N, 3)
    accepted_frames.append(cur_frame)

    def _quick_bond_rms_err(frame_N3: np.ndarray, eq) -> float:
        if eq.bonds.size == 0:
            return 0.0
        bi, bj = eq.bonds[:,0], eq.bonds[:,1]
        d = np.linalg.norm(frame_N3[bi] - frame_N3[bj], axis=1) * analyse_cfg.std
        return float(np.sqrt(np.mean((d - eq.r0)**2)))

    print(f"[Sanity] Seed bond RMS error (nm): {_quick_bond_rms_err(cur_frame[0], eq):.4f}")
#     stop
    
    ## Set up done, let's get into the sampling+inference process
    steps_done = 0
    chunk_idx = 0
    with tqdm(total=total_steps, desc="Accepted steps", position=0, ncols=100) as pbar_total:
        while steps_done < total_steps:
            steps_to_make = min(chunk_steps, total_steps - steps_done)

            # ---- sample this chunk with its own bar ----
            with tqdm(total=steps_to_make,
                      desc=f"Chunk {chunk_idx}: sampling",
                      position=1, leave=False, ncols=100) as pbar_chunk:

                chunk_frames = [cur_frame]  # include starting frame at index 0
                for _ in range(steps_to_make):
                    batch = model.sample(batch, ode_steps=ode_steps)
                    f_np = batch_to_numpy(batch)           # (B, N, 3)
                    chunk_frames.append(f_np)
                    pbar_chunk.update(1)
                
#                 print('Len of chunk frames is: ', len(chunk_frames))
            # ---- build chunk array ----
            traj_chunk_BTNC = _stack_traj(chunk_frames)  # (B, steps_to_make+1, N, 3)
#             print('Shape of traj_chunk_BTNC is: ', traj_chunk_BTNC.shape)
            
            B = traj_chunk_BTNC.shape[0]

            if B == 1:
                last_ok_idx, last_ok_frame, rep = _choose_resume_from_chunk_single(
                    traj_chunk_BTNC[0], eq, inf_cfg
                )
                _append_and_clip(accepted_frames, traj_chunk_BTNC, last_ok_idx)
#                 print('Accepted frames len after sampling chunk is: ', len(accepted_frames))

                cur_frame = last_ok_frame[None, ...]
                set_batch_positions(batch, cur_frame)

                route_from_report(rep, mode="DFS")
                if last_ok_idx == 0:
                    print("\n [STOP] No additional frames accepted in this chunk. Reached generator limit... ")
                    break

                steps_done += last_ok_idx
                pbar_total.update(last_ok_idx)

            else:
                last_ok_idx, last_ok_frame, winner_idx = _choose_resume_from_chunk_batch(
                    traj_chunk_BTNC, eq, inf_cfg
                )

                # append only winner’s accepted frames (tile back to B for shape consistency)
                winner_chunk_BTNC = np.tile(traj_chunk_BTNC[winner_idx][None, ...], (B, 1, 1, 1))
                _append_and_clip(accepted_frames, winner_chunk_BTNC, last_ok_idx)
                
#                 print('Accepted frames len after sampling chunk is: ', len(accepted_frames))
                
                # resume from winner’s last accepted frame, replicated across batch
                cur_frame = np.tile(last_ok_frame[None, ...], (B, 1, 1))
                set_batch_positions(batch, cur_frame)

                if last_ok_idx == 0:
                    print(f"\n [STOP] Winner idx {winner_idx} failed at the starting frame of the chunk.")
                    break

                steps_done += last_ok_idx
                pbar_total.update(last_ok_idx)
                print(f"\n [BoN] Winner={winner_idx}, accepted={last_ok_idx} steps this chunk.")

            chunk_idx += 1

    # -------- Save the accepted trajectory --------
    # accepted_frames is a list of (B,N,3); if B>1, it tracks the winner continuation only.
    final_traj = _stack_traj(accepted_frames)  # (B, T_acc, N, 3)
    np.save(samples_path, final_traj)
    print(f"[DONE] samples saved at {samples_path}")

if __name__ == "__main__":
    main()
