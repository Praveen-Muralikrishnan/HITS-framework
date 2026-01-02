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
    sample_cfg, inf_cfg, data_cfg = cfg.sample, cfg.inference, cfg.data
    name, csv_path, generator_limit_hit = sample_cfg.name, sample_cfg.csv_path, False
    total_steps, chunk_steps = int(sample_cfg.traj_length), int(sample_cfg.chunk_steps)
    ode_steps = int(sample_cfg.ode_steps)
    steps_done, chunk_idx = 0, 0

    # -------- Data & model --------
    
    # ---- your basin representative frames ----
    BASIN_REP_FRAMES = {
        "basin1": 568650,
        "basin2": 649488,
        "basin3": 181889,
        "basin4": 363157,
    }
    
    basin = sample_cfg.basin
    rep_idx = BASIN_REP_FRAMES[basin]
    
    dataset = instantiate(cfg.data, _convert_="all")

    sample_item = dataset[rep_idx]
    
#     print(sample_item['batch_0'].x[:5])
#     stop
    
    dataset = Subset(dataset, range(100))
    loader0 = DataLoader(
        [sample_item],
        batch_size=int(sample_cfg.samples),
        shuffle=False,
        drop_last=False,
    )
    
    batch_dict = next(iter(loader0))
    batch = batch_dict["batch_0"]              # initial condition at basin center
    
    model = instantiate(sample_cfg.model_loader, _convert_="all")

    # -------- Inference reference extraction (equilibrium metrics) --------
    eq = extract_eq_bonds_angles(cfg, inf_cfg)
    
        # ensure your model frames (N_model) match prmtop atom count (N_top)
    N_model = batch_to_numpy(batch).shape[1]
    N_top   = int(eq.bonds.max()) + 1 if eq.bonds.size else N_model
    assert N_model == N_top, f"Model atoms ({N_model}) == PRMTOP indices need ({N_top})"

        # Accumulator of accepted frames (each is (1,N,3))
    accepted_frames, cur_frame = [], batch_to_numpy(batch) # each is (1,N,3), (B, N, 3)
    
    ## -------- Sanity check module. Can be removed without repurcussion --------
    print(f"[Sanity] Seed bond RMS error (nm): {_quick_bond_rms_err(cur_frame[0], eq, inf_cfg.std):.4f}")
    
    ## -------- sampling+inference process --------
        # --- Timing the full while-loop ---
    with timed() as t:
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

                # ---- build chunk array ----
                traj_chunk_BTNC = _stack_traj(chunk_frames)  # (B, steps_to_make+1, N, 3)
                B = traj_chunk_BTNC.shape[0]

                if B == 1:
                    if not accepted_frames:
                        accepted_frames.append(chunk_frames[0])  # shape (1, N, 3)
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
                        generator_limit_hit = True
                        break

                    steps_done += last_ok_idx
                    pbar_total.update(last_ok_idx)

                else:
                    last_ok_idx, last_ok_frame, winner_idx = _choose_resume_from_chunk_batch(
                        traj_chunk_BTNC, eq, inf_cfg
                    )

                    # append only winner’s accepted frames (tile back to B for shape consistency)
#                     winner_chunk_BTNC = np.tile(traj_chunk_BTNC[winner_idx][None, ...], (B, 1, 1, 1))
                    winner_chunk_BTNC = traj_chunk_BTNC[winner_idx:winner_idx+1]
                    _append_and_clip(accepted_frames, winner_chunk_BTNC, last_ok_idx)

    #                 print('Accepted frames len after sampling chunk is: ', len(accepted_frames))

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

    # -------- Prep the accepted trajectory --------
    # accepted_frames is a list of (1,N,3)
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
