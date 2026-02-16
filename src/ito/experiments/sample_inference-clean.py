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

# --- Import inference helpers ---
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

    ## -------- Initializing variables from configs--------
    sample_cfg, inf_cfg, data_cfg = cfg.sample, cfg.inference, cfg.data
    name, csv_path, generator_limit_hit = sample_cfg.name, sample_cfg.csv_path, False
    total_steps, chunk_steps = int(sample_cfg.traj_length), int(sample_cfg.chunk_steps)
    steps_done, chunk_idx = 0, 0

    ## Get an initial batch to send into model.sample. Choose a random initial frame: set shuffle = True.
    dataset = instantiate(data_cfg, _convert_="all")
    loader = DataLoader(
                        dataset,
                        batch_size=int(sample_cfg.samples),
                        shuffle=True,
                        drop_last=False,
                    )
    batch_dict = next(iter(loader))
    batch = batch_dict["batch_0"]
    
    ## Load the trained model
    model = instantiate(sample_cfg.model_loader, _convert_="all")

    # Inference reference extraction (equilibrium metrics)
    eq = extract_eq_bonds_angles(cfg, inf_cfg)
    
    # Sanity check: ensure your atom count in model frames (N_model) match prmtop atom count (N_top). Can be removed without repurcussion
    N_model = batch_to_numpy(batch).shape[1]
    N_top   = int(eq.bonds.max()) + 1 if eq.bonds.size else N_model
    assert N_model == N_top, f"Model atoms ({N_model}) == PRMTOP indices need ({N_top})"

    # Initialize variables needed for sampling with inference
    accepted_frames, cur_frame = [], batch_to_numpy(batch) # each is (1,N,3), (B, N, 3)
    
    ## Sanity check module. Can be removed without repurcussion
    print(f"[Sanity] Seed bond RMS error (nm): {_quick_bond_rms_err(cur_frame[0], eq, inf_cfg.std):.4f}")
    
    ## sampling+inference process
    with timed() as t:
        with tqdm(total=total_steps, desc="Accepted steps", position=0, ncols=100) as pbar_total:
            while steps_done < total_steps:
                
                steps_to_make = min(chunk_steps, total_steps - steps_done)
                
                ## Loop for a chunk
                with tqdm(total=steps_to_make,
                          desc=f"Chunk {chunk_idx}: sampling",
                          position=1, leave=False, ncols=100) as pbar_chunk:

                    chunk_frames = [cur_frame]  # include starting frame at index 0
                    for step in range(steps_to_make):
                        try:
                            batch = model.sample(batch, ode_steps=int(sample_cfg.ode_steps))
                            chunk_frames.append(batch_to_numpy(batch)) # [(B, N, 3)]
                            pbar_chunk.update(1)
                        except Exception as e:
                            print(f"[Sampling crashed at step {step}] {type(e).__name__}: {e}")
                            break

                # build chunk array
                traj_chunk = _stack_traj(chunk_frames)  # (B, steps_to_make+1, N, 3)
                B = traj_chunk.shape[0]
                
                last_ok_idx, last_ok_frame, winner_idx = _choose_resume_from_chunk_batch(
                    traj_chunk, eq, inf_cfg)

                winner_chunk = traj_chunk[winner_idx:winner_idx+1]
                _append_and_clip(accepted_frames, winner_chunk, last_ok_idx)

                # resume from winner’s last accepted frame, replicated across batch
                cur_frame = np.tile(last_ok_frame[None, ...], (B, 1, 1))
                set_batch_positions(batch, cur_frame)

                if last_ok_idx == 0:
                    print(f"\n [STOP] Winner idx {winner_idx} failed at the starting frame of the chunk.")
                    generator_limit_hit = True
                    break

                steps_done += last_ok_idx
                pbar_total.update(last_ok_idx)
                print(f"\n [BoN] Winner={winner_idx}, accepted={last_ok_idx} steps this chunk.")

                chunk_idx += 1
                
    elapsed = t()

    # Accepted_frames is a list of (1,N,3)
    final_traj = _stack_traj(accepted_frames)  # (1, T_acc, N, 3)
    final_traj = final_traj[0]                # (T_acc, N, 3)
    
    # -------- Saving the final trajectory --------
    samples_dir  = os.path.join(sample_cfg.root, sample_cfg.checkpoint_dir)
    samples_path = os.path.join(samples_dir, sample_cfg.traj_name)
    os.makedirs(samples_dir, exist_ok=True)
    np.save(samples_path, final_traj)
    
    # --- Append benchmark row ---
    try:
        append_sample_inference_row(
            csv_path,
            name=name,
            total_sample_steps=total_steps,
            chunk_steps=chunk_steps,
            time_taken_sec=elapsed,
            generator_limit_reached=generator_limit_hit,
        )
        print(f"[bench] wrote: {csv_path}")
    except Exception as e:
        print(f"[bench][WARN] failed to write CSV: {e}")

    print(f"[DONE] samples saved at {samples_path}")

if __name__ == "__main__":
    main()
