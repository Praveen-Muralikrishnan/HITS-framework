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

TrajsIn = Union[np.ndarray, List[np.ndarray], md.Trajectory, List[md.Trajectory]]

@hydra.main(config_path="../configs", config_name="base", version_base=None)
def main(cfg: DictConfig):
    
    analyse_cfg = cfg.analysis
    analysis_dir = os.path.join(analyse_cfg.root, analyse_cfg.analysis_dir)
    os.makedirs(analysis_dir, exist_ok=True)

    if analyse_cfg.train_traj is True:
        num_atoms = analyse_cfg.atoms_per_mol
        trajs = np.load(analyse_cfg.trajs)
        num_mols = trajs.shape[0] // num_atoms
        trajs = trajs.reshape(num_mols, num_atoms, 3)
    else:
        trajs = np.load(analyse_cfg.trajs)
        print(trajs.shape)
        
    std = analyse_cfg.std
    trajs = trajs*std

    ## Get reference trajs
    if analyse_cfg.tetrapeptide is True:
        if cfg.data.xtcname is None:
            cfg.data.xtcname = analyse_cfg.seq
            
        if cfg.data.pdbname is None:
            cfg.data.pdbname = analyse_cfg.seq
        filename = os.path.join(cfg.data.path, analyse_cfg.seq, f"{cfg.data.xtcname}.xtc")
        topology = os.path.join(cfg.data.path, analyse_cfg.seq, f"{cfg.data.pdbname}.pdb")
        topology = md.load(topology).topology
        ref_trajs = [md.load_xtc(filename, topology).center_coordinates().xyz]

    else:
        filenames = [os.path.join(cfg.data.path, f"alanine-dipeptide-{i}-250ns-nowater.xtc") for i in range(3)]
        topology = os.path.join(cfg.data.path, "alanine-dipeptide-nowater.pdb")
        topology = md.load(topology).topology
        ref_trajs = [md.load_xtc(fn, topology) for fn in filenames]
        ref_trajs = [t.center_coordinates().xyz for t in ref_trajs]
        
    # turn arrays into lists of (T, N, 3)
    samp_list = _to_list(trajs)
    ref_list  = _to_list(ref_trajs)

    if analyse_cfg.VAMP2 is True:
        vamp2_score = get_vamp2(trajs=trajs, topology=topology, lag=1)
        ref_vamp2_score = get_vamp2(ref_trajs, topology=topology, lag=analyse_cfg.lag)
        json.dump(
            {"vamp2": vamp2_score, "ref_vamp2": ref_vamp2_score},
            open(os.path.join(analysis_dir, "vamp2_scores.json"), "w"),
            indent=4,
        )

        print(f"VAMP2 score: {vamp2_score}")
        print(f"Reference VAMP2 score: {ref_vamp2_score}")
    
    # Marginals of phi and psi
    
    print(trajs.shape)
    samp_diheds = [compute_dihedral_angles(tr, topology) for tr in samp_list]
    phi_ref, psi_ref = compute_dihedral_angles(np.concatenate(ref_list), topology)

    if analyse_cfg.Marginals is True:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))

        for i, (phi_i, psi_i) in enumerate(samp_diheds):
            plot_marginal(ax[0], phi_i, label=f"ITO {i+1}")
            plot_marginal(ax[1], psi_i, label=f"ITO {i+1}")

        # MD overlay
        plot_marginal(ax[0], phi_ref, label="MD")
        ax[0].set_xlabel("Phi"); ax[0].set_ylabel("Frequency")

        plot_marginal(ax[1], psi_ref, label="MD")
        ax[1].set_xlabel("Psi")

        if not analyse_cfg.no_plot_start and len(samp_diheds) > 0:
            ax[0].vlines(samp_diheds[0][0][0], 0, 1, linestyle="--", color="k")
            ax[1].vlines(samp_diheds[0][1][0], 0, 1, linestyle="--", color="k", label="Start")

        ax[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.tight_layout()
        plt.savefig(os.path.join(analysis_dir, "marginals.pdf"), bbox_inches="tight")

    # Get evolution of marginals with sampling
    if analyse_cfg.marginal_evol:
        # helper: common plotting for a given end index
        def _plot_until(end_idx, suffix):
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))

            # plot each sampled trajectory up to end_idx (different color per traj)
            for ti, (phi_i, psi_i) in enumerate(samp_diheds):
                e = min(end_idx, len(phi_i))
                if e <= 0:
                    continue
                plot_marginal(ax[0], phi_i[:e], label=f"ITO {ti+1}")
                plot_marginal(ax[1], psi_i[:e], label=f"ITO {ti+1}")

            # overlay MD reference once
            plot_marginal(ax[0], phi_ref, label="MD")
            ax[0].set_xlabel("Phi")
            ax[0].set_ylabel("Frequency")
            ax[0].set_title(f'Phi Marginal - {end_idx} samples')

            plot_marginal(ax[1], psi_ref, label="MD")
            ax[1].set_xlabel("Psi")
            ax[1].set_title(f'Psi Marginal - {end_idx} samples')

            # optional start marker from the first sampled trajectory
            if not analyse_cfg.no_plot_start and len(samp_diheds) > 0 and len(samp_diheds[0][0]) > 0:
                ax[0].vlines(samp_diheds[0][0][0], 0, 1, linestyle="--", color="k")
                ax[1].vlines(samp_diheds[0][1][0], 0, 1, linestyle="--", color="k", label="Start")

            # keep legend tidy even with many trajectories
            ax[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
            fig.tight_layout()
            plt.savefig(os.path.join(analysis_dir, f"marginals_{suffix}.pdf"), bbox_inches="tight")
            plt.close(fig)

        # ------- option A: split into equal parts -------
        if "marg_evol_part" in analyse_cfg:
            # define T based on the shortest trajectory so we don’t overrun
            T_min = min((len(phi_i) for (phi_i, _) in samp_diheds), default=0)
            if T_min > 0:
                n_parts = analyse_cfg.marg_evol_part
                chunk = max(1, T_min // max(1, n_parts))
                for i in range(n_parts):
                    end = (i + 1) * chunk if i < n_parts - 1 else T_min
                    _plot_until(end, f"{end}samples")

        # ------- option B: explicit end sample counts -------
        if "marg_evol_samples" in analyse_cfg:
            T_min = min((len(phi_i) for (phi_i, _) in samp_diheds), default=0)
            for end in analyse_cfg.marg_evol_samples:
                end_eff = min(int(end), T_min)
                if end_eff > 0:
                    _plot_until(end_eff, f"{end_eff}samples")

    # Ramachandran Plots
    
    if analyse_cfg.Ramachandran is True:
        fig, ax = plt.subplots(figsize=(5, 4))

        # one color per sampled trajectory
        for i, tr in enumerate(samp_list):
            phi_i, psi_i = compute_dihedral_angles(tr, topology)
            ax.plot(phi_i, psi_i, ".", alpha=0.20, label=f"ITO {i+1}")

        # MD reference (single neutral overlay)
        phi_ref, psi_ref = compute_dihedral_angles(np.concatenate(ref_list), topology)
        ax.plot(phi_ref, psi_ref, ".", alpha=0.08, color="k", label="MD (ref)")

        if not analyse_cfg.no_plot_start and len(samp_list) > 0:
            phi0, psi0 = compute_dihedral_angles(samp_list[0], topology)
            ax.plot(phi0[0], psi0[0], marker="x", color="k", label="Start")

        ax.set_xlabel("Phi"); ax.set_ylabel("Psi")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.tight_layout()
        plt.savefig(os.path.join(analysis_dir, "ramachandran.pdf"), bbox_inches="tight")
        plt.show()

    # Visualize trajectories
    
    if analyse_cfg.gen_visual is True:
        xtc_out = analyse_cfg.xtc_name
        gro_out = analyse_cfg.gro_name
        ## Load numpy coords (T, N, 3)
        xyz = trajs
        if xyz.ndim ==4:
            n_traj, T, N, _ = xyz.shape
            xyz = xyz.reshape(n_traj * T, N, 3)  # keeps traj-major, then time order
        ## Get topology
        if analyse_cfg.tetrapeptide is True: 
            topology = os.path.join(cfg.data.path, analyse_cfg.seq, f"{cfg.data.pdbname}.pdb")
            top = md.load(topology).topology
        else:
            top = get_ala2_top(cfg.data.path)
        traj = md.Trajectory(xyz=xyz, topology=top)
        ## Save to XTC
        xtcout_path = os.path.join(analysis_dir, xtc_out)
        groout_path = os.path.join(analysis_dir, gro_out)        
        traj.save(xtcout_path)
        traj[1].save_gro(groout_path)
        print(f"Wrote {xtcout_path} and {groout_path}")
        
        
    # Get bond distributions
    if analyse_cfg.tetrapeptide is True: 
        topology = os.path.join(cfg.data.path, analyse_cfg.seq, f"{cfg.data.pdbname}.pdb")
        top = md.load(topology).topology
    else:
        top = get_ala2_top(cfg.data.path)
        
    if analyse_cfg.bond_dist is True:
        bonds = [(a.index, b.index) for a, b in top.bonds]
        # reference distances once
        t_r = md.Trajectory(xyz=_concat(ref_list), topology=top)
        d_r = md.compute_distances(t_r, bonds)

        # distances per sampled traj
        d_s_list = [md.compute_distances(md.Trajectory(xyz=s, topology=top), bonds) for s in samp_list]

        bondout_path = os.path.join(analysis_dir, "bond_dist.pdf")
        with PdfPages(bondout_path) as pdf:
            for bi, (i, j) in enumerate(bonds):
                ai, aj = top.atom(i), top.atom(j)
                title = f"Bond: {_atom_label(ai)} — {_atom_label(aj)}"

                plt.figure(figsize=(7, 4))
                plt.hist(d_r[:, bi], bins=25, density=True, alpha=0.1, label="Ref (MD)")
                for ti, d_s in enumerate(d_s_list):
                    plt.hist(d_s[:, bi], bins=25, density=True, alpha=0.6, label=f"ITO {ti+1}")
                plt.xlabel("Distance (nm)"); plt.ylabel("Density"); plt.title(title)
                plt.legend(loc="upper right", ncol=2, fontsize=8)
                plt.tight_layout(); pdf.savefig(); plt.close()

        print(f"Saved bond distributions to {bondout_path}")
        
    # Get bond time series
    
    if analyse_cfg.bond_time_series is True:
        bonds = [(a.index, b.index) for a, b in top.bonds]
        t_r = md.Trajectory(xyz=_concat(ref_list), topology=top)
        d_r = md.compute_distances(t_r, bonds)

        d_s_list = [md.compute_distances(md.Trajectory(xyz=s, topology=top), bonds) for s in samp_list]

        lag = analyse_cfg.lag
        idx_r = np.arange(0, d_r.shape[0])
        t_ps_ref = idx_r * lag

        bondtsout_path = os.path.join(analysis_dir, "bond_time_series.pdf")
        with PdfPages(bondtsout_path) as pdf:
            for bi, (i, j) in enumerate(bonds):
                ai, aj = top.atom(i), top.atom(j)
                title = f"Bond length vs time: {_atom_label(ai)} — {_atom_label(aj)}"

                plt.figure(figsize=(8, 4))
                plt.plot(t_ps_ref, d_r[:, bi], lw=1.5, alpha=1, label="Ref (MD)")

                for ti, d_s in enumerate(d_s_list):
                    idx = np.arange(0, d_s.shape[0])
                    t_ps = idx * lag
                    plt.plot(t_ps, d_s[:, bi], lw=1.5, alpha=0.8, label=f"ITO {ti+1}")

                plt.xlim(0, t_ps[-1])    
                plt.xlabel("Time (ps)"); plt.ylabel("Distance (nm)"); plt.title(title)
                plt.legend(loc="upper right", ncol=2, fontsize=8)
                plt.tight_layout(); pdf.savefig(); plt.close()


        print(f"Saved bond time series to {bondtsout_path}")
        
    ## Get angle distributions

    if analyse_cfg.angle_dist is True:
        angles = _angle_triplets_from_topology(top)
        t_r = md.Trajectory(xyz=_concat(ref_list), topology=top)
        a_r = np.degrees(md.compute_angles(t_r, angles))

        a_s_list = [np.degrees(md.compute_angles(md.Trajectory(xyz=s, topology=top), angles)) for s in samp_list]

        angleout_path = os.path.join(analysis_dir, "angle_dist.pdf")
        with PdfPages(angleout_path) as pdf:
            for ai, (i, j, k) in enumerate(angles):
                at_i, at_j, at_k = top.atom(i), top.atom(j), top.atom(k)
                title = f"Angle: {_atom_label(at_i)} — {_atom_label(at_j)} — {_atom_label(at_k)}"

                plt.figure(figsize=(7, 4))
                plt.hist(a_r[:, ai], bins=25, density=True, alpha=1, label="Ref (MD)")
                for ti, a_s in enumerate(a_s_list):
                    plt.hist(a_s[:, ai], bins=25, density=True, alpha=0.6, label=f"ITO {ti+1}")
                plt.xlabel("Angle (degrees)"); plt.ylabel("Density"); plt.title(title)
                plt.legend(loc="upper right", ncol=2, fontsize=8)
                plt.tight_layout(); pdf.savefig(); plt.close()

        print(f"Saved angle distributions PDF to {angleout_path}")

    ## Get angle distributions

    if analyse_cfg.angle_time_series is True:
        angles = _angle_triplets_from_topology(top)
        t_r = md.Trajectory(xyz=_concat(ref_list), topology=top)
        a_r = np.degrees(md.compute_angles(t_r, angles))

        a_s_list = [np.degrees(md.compute_angles(md.Trajectory(xyz=s, topology=top), angles)) for s in samp_list]

        lag = analyse_cfg.lag
        idx_r = np.arange(0, a_r.shape[0])
        t_ps_ref = idx_r * lag

        angletsout_path = os.path.join(analysis_dir, "angle_time_series.pdf")
        with PdfPages(angletsout_path) as pdf:
            for ai, (i, j, k) in enumerate(angles):
                at_i, at_j, at_k = top.atom(i), top.atom(j), top.atom(k)
                title = f"Angle vs time: {_atom_label(at_i)} — {_atom_label(at_j)} — {_atom_label(at_k)}"

                plt.figure(figsize=(8, 4))
                plt.plot(t_ps_ref, a_r[:, ai], lw=1.5, alpha=1, label="Ref (MD)")

                for ti, a_s in enumerate(a_s_list):
                    idx = np.arange(0, a_s.shape[0])
                    t_ps = idx * lag
                    plt.plot(t_ps, a_s[:, ai], lw=1.5, alpha=0.8, label=f"ITO {ti+1}")
                
                plt.xlim(0, t_ps[-1])    
                plt.ylabel("Angle (degrees)"); plt.xlabel("Time (ps)"); plt.title(title)
                plt.legend(loc="upper right", ncol=2, fontsize=8)
                plt.tight_layout(); pdf.savefig(); plt.close()


        print(f"Saved angle time series PDF to {angletsout_path}")
        
    if analyse_cfg.wasserstein is True:
        
        # ========== BONDS ==========
        bonds = [(a.index, b.index) for a, b in top.bonds]
        t_r_b = md.Trajectory(xyz=_concat(ref_list), topology=top)
        d_r = md.compute_distances(t_r_b, bonds)  # (T_ref, n_bonds)

        d_s_list = [md.compute_distances(md.Trajectory(xyz=s, topology=top), bonds) for s in samp_list]

        wd_bonds_per_traj = []
        for ds in d_s_list:
            # one WD per bond; safe (NaN if either side empty)
            wds = np.array([_safe_wasserstein(ds[:, bi], d_r[:, bi]) for bi in range(d_r.shape[1])], dtype=float)
            wd_bonds_per_traj.append(wds)

        bonds_per_traj_stats, bonds_overall = _wdist_summary(wd_bonds_per_traj)

        # ----- ANGLES -----
        angles = _angle_triplets_from_topology(top)
        t_r_a = md.Trajectory(xyz=_concat(ref_list), topology=top)
        a_r = np.degrees(md.compute_angles(t_r_a, angles))  # (T_ref, n_angles)

        a_s_list = [np.degrees(md.compute_angles(md.Trajectory(xyz=s, topology=top), angles)) for s in samp_list]

        wd_angles_per_traj = []
        for asamp in a_s_list:
            wds = np.array([_safe_wasserstein(asamp[:, ai], a_r[:, ai]) for ai in range(a_r.shape[1])], dtype=float)
            wd_angles_per_traj.append(wds)

        angles_per_traj_stats, angles_overall = _wdist_summary(wd_angles_per_traj)

        # ========== SAVE ==========
        wout = {
            "bonds": {
                "per_traj": bonds_per_traj_stats,       # mean/std across bonds for each sampled traj
                "overall": bonds_overall,               # mean/std across sampled-traj means
                # optional: uncomment to save raw per-bond arrays (can be large)
                # "per_traj_raw": [arr.tolist() for arr in wd_bonds_per_traj],
            },
            "angles": {
                "per_traj": angles_per_traj_stats,
                "overall": angles_overall,
                # "per_traj_raw": [arr.tolist() for arr in wd_angles_per_traj],
            },
        }
        ws_path = os.path.join(analysis_dir, "wasserstein_stats.json")
        with open(ws_path, "w") as f:
            json.dump(wout, f, indent=2)

        print("[Wasserstein] Bonds mean±std across traj means: "
              f"{wout['bonds']['overall']['mean_of_means']:.6f} ± {wout['bonds']['overall']['std_of_means']:.6f}")
        print("[Wasserstein] Angles mean±std across traj means: "
              f"{wout['angles']['overall']['mean_of_means']:.6f} ± {wout['angles']['overall']['std_of_means']:.6f}")
        print(f"[Wasserstein] Wrote {ws_path}")
        
        # Defaults if not set in YAML
        # ===== Scatter plots of mean Wasserstein per feature with pass/fail =====
        BOND_TOL_NM   = float(getattr(analyse_cfg, "bond_tol_nm", 0.001))
        ANGLE_TOL_DEG = float(getattr(analyse_cfg, "angle_tol_deg", 1.0))
        OUTDIR = analysis_dir

        wd_bonds_stack  = np.vstack(wd_bonds_per_traj)  if len(wd_bonds_per_traj)  else np.empty((0, 0))
        wd_angles_stack = np.vstack(wd_angles_per_traj) if len(wd_angles_per_traj) else np.empty((0, 0))

        # NaN-safe means across sampled trajs, feature-wise
        w_bond = np.nanmean(wd_bonds_stack, axis=0) if wd_bonds_stack.size else np.array([])
        w_ang  = np.nanmean(wd_angles_stack,  axis=0) if wd_angles_stack.size else np.array([])
        
        print("[WD] bonds: n_traj=", len(wd_bonds_per_traj),
      " n_features=", (wd_bonds_per_traj[0].size if wd_bonds_per_traj else 0),
      " finite ratio=",
      (np.isfinite(w_bond).sum()/w_bond.size if w_bond.size else 0))

        print("[WD] angles: n_traj=", len(wd_angles_per_traj),
              " n_features=", (wd_angles_per_traj[0].size if wd_angles_per_traj else 0),
              " finite ratio=",
              (np.isfinite(w_ang).sum()/w_ang.size if w_ang.size else 0))


        # --- Bonds scatter ---
        if w_bond.size:
            x_all = np.arange(w_bond.shape[0])
            finite = np.isfinite(w_bond)
            x = x_all[finite]; y = w_bond[finite]

            pass_bond = y <= BOND_TOL_NM
            with PdfPages(os.path.join(OUTDIR, "bond_wasserstein_scatter.pdf")) as pdf:
                plt.figure(figsize=(8, 3.4))
                if pass_bond.any():
                    plt.scatter(x[pass_bond], y[pass_bond], s=10, label="pass")
                if (~pass_bond).any():
                    plt.scatter(x[~pass_bond], y[~pass_bond], s=12, label="fail")
                plt.axhline(BOND_TOL_NM, ls="--", lw=1, label=f"tol={BOND_TOL_NM:.3f} nm")
                plt.xlabel("Bond index"); plt.ylabel("Wasserstein (nm)"); plt.legend()
                plt.tight_layout(); pdf.savefig(); plt.close()

        # --- Angles scatter ---
        if w_ang.size:
            x_all = np.arange(w_ang.shape[0])
            finite = np.isfinite(w_ang)
            x = x_all[finite]; y = w_ang[finite]

            pass_ang = y <= ANGLE_TOL_DEG
            with PdfPages(os.path.join(OUTDIR, "angle_wasserstein_scatter.pdf")) as pdf:
                plt.figure(figsize=(8, 3.4))
                if pass_ang.any():
                    plt.scatter(x[pass_ang], y[pass_ang], s=10, label="pass")
                if (~pass_ang).any():
                    plt.scatter(x[~pass_ang], y[~pass_ang], s=12, label="fail")
                plt.axhline(ANGLE_TOL_DEG, ls="--", lw=1, label=f"tol={ANGLE_TOL_DEG:.1f}°")
                plt.xlabel("Angle index"); plt.ylabel("Wasserstein (deg)"); plt.legend()
                plt.tight_layout(); pdf.savefig(); plt.close()

        
### Functions to help with analysis
def plot_marginal(ax, marginal, bins=64, label=None):
    bin_heights, _ = np.histogram(
        marginal, range=(-np.pi, np.pi), bins=bins, density=True
    )
    plot_marginal_dist(ax, bin_heights, label=label, linestyle="-")


def plot_marginal_dist(ax, bin_heights, linestyle="-", c=None, label=None):
    bin_edges = np.linspace(-np.pi, np.pi, len(bin_heights) + 1)
    bin_widths = np.diff(bin_edges)
    bin_heights /= bin_heights.mean() * bin_widths.sum()
    bin_heights = np.append(bin_heights, bin_heights[-1])

    ax.step(
        bin_edges,
        bin_heights,
        where="post",
        linestyle=linestyle,
        c=c,
        label=label,
    )
    ax.semilogy()


def compute_dihedral_angles(traj, topology):
    traj = md.Trajectory(xyz=traj, topology=topology)
    phi_atoms_idx = [4, 6, 8, 14]
    phi = md.compute_dihedrals(traj, indices=[phi_atoms_idx])[:, 0]
    psi_atoms_idx = [6, 8, 14, 16]
    psi = md.compute_dihedrals(traj, indices=[psi_atoms_idx])[:, 0]

    return phi, psi


def featurize_trajs(trajs, topology):
    featurized_trajs = np.stack([featurize_traj(traj, topology) for traj in trajs])
    nan_mask = np.isnan(featurized_trajs).any(axis=(1, 2))

    return featurized_trajs[~nan_mask]


def featurize_traj(traj, topology):
    phi, psi = compute_dihedral_angles(traj, topology)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)

    features = np.stack([cos_phi, sin_phi, cos_psi, sin_psi]).T
    return features


def get_vamp2(trajs, lag, topology):
    featurized_trajs = featurize_trajs(trajs, topology)
    vamp = decomposition.VAMP(lag).fit_fetch(featurized_trajs)
    vamp2_score = vamp.score(2)

    return vamp2_score

def _to_list(trajs: TrajsIn) -> List[np.ndarray]:
    """Return list of (T_i, N, 3) arrays."""
    if isinstance(trajs, md.Trajectory):
        return [trajs.xyz]
    if isinstance(trajs, list):
        out = []
        for t in trajs:
            out.append(t.xyz if isinstance(t, md.Trajectory) else np.asarray(t))
        return out
    arr = np.asarray(trajs)
    if arr.ndim == 3:
        return [arr]
    if arr.ndim == 4:
        return [arr[i] for i in range(arr.shape[0])]
    raise ValueError(f"Unsupported shape: {arr.shape}")

def _concat(list_xyz: List[np.ndarray]) -> np.ndarray:
    return np.concatenate(list_xyz, axis=0)

def _atom_label(atom: md.core.topology.Atom) -> str:
    return f"{atom.residue.name}{atom.residue.index}:{atom.name}({atom.index})"
    
def _angle_triplets_from_topology(top: md.Topology):
    """All unique (i, j, k) with j as vertex and i,k bonded to j."""
    nbrs = {a.index: set() for a in top.atoms}
    for a, b in top.bonds:
        nbrs[a.index].add(b.index)
        nbrs[b.index].add(a.index)
    triplets = []
    for j in nbrs:
        for i, k in combinations(sorted(nbrs[j]), 2):
            triplets.append((i, j, k))
    return triplets

def _wdist_summary(per_traj_arrays):
    """per_traj_arrays: list of 1D arrays (may contain NaN). NaN-safe mean/std."""
    per_traj_stats = []
    for i, arr in enumerate(per_traj_arrays):
        arr = np.asarray(arr)
        if arr.size == 0 or ~np.isfinite(arr).any():
            per_traj_stats.append({"traj": int(i), "mean": float("nan"), "std": 0.0})
        else:
            per_traj_stats.append({
                "traj": int(i),
                "mean": float(np.nanmean(arr)),
                "std": float(np.nanstd(arr, ddof=1)) if np.isfinite(arr).sum() > 1 else 0.0,
            })
    means = np.array([x["mean"] for x in per_traj_stats], dtype=float)
    finite_means = means[np.isfinite(means)]
    overall = {
        "mean_of_means": float(np.nanmean(finite_means)) if finite_means.size else float("nan"),
        "std_of_means": float(np.nanstd(finite_means, ddof=1)) if finite_means.size > 1 else 0.0,
    }
    return per_traj_stats, overall

def _safe_wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """Wasserstein ignoring NaNs; returns np.nan if either side is empty after filtering."""
    a = np.asarray(a); b = np.asarray(b)
    fa = np.isfinite(a); fb = np.isfinite(b)
    if not fa.any() or not fb.any():
        return np.nan
    return float(wasserstein_distance(a[fa], b[fb]))

def _finite_1d(x):
    x = np.asarray(x, float).ravel()
    return x[np.isfinite(x)]

if __name__ == "__main__":
    main()
