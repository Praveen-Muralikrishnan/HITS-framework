import torch, pytorch_lightning as pl
from torch.utils.data import random_split, Subset
from torch_geometric.loader import DataLoader
from hydra.utils import instantiate
import os
from ito.data.subset_select import select_ala2_subset_phi_psi

def get_dataloaders(cfg):
    """
    Instantiate dataset and return train/val dataloaders using Hydra config.
    """
    dataset = instantiate(cfg.data, _convert_="all")
    
    seed = cfg.dataloader.seed
    pl.seed_everything(seed if seed is not None else 42)
    g = torch.Generator().manual_seed(seed)

    train_ratio = cfg.dataloader.train_ratio if "train_ratio" in cfg.dataloader else 0.8
    limit = cfg.dataloader.limit
    if limit is not None:
        subset_strategy = getattr(cfg.dataloader, "subset_strategy", False)
        
        if not subset_strategy:
            idx = torch.randperm(len(dataset), generator=g)[:limit]  # random subset
            # If you prefer the first N deterministically: idx = torch.arange(limit)
            dataset = Subset(dataset, idx)
        else:
            pdb_path = os.path.join(cfg.data.path, cfg.dataloader.pdbname)
            scan_size = getattr(cfg.dataloader, "scan_size", 16384)
            n_bins_phi_psi= getattr(cfg.dataloader, "n_bins_phi_psi", 72)
            n_bins_dphi_dpsi= getattr(cfg.dataloader, "n_bins_dphi_dpsi", 60)
            min_per_state_bin= getattr(cfg.dataloader, "min_per_state_bin", 10)
            barrier_q_lo= getattr(cfg.dataloader, "barrier_q_lo", 0.50)
            barrier_q_hi= getattr(cfg.dataloader, "barrier_q_hi", 0.99)
            n_step_bins= getattr(cfg.dataloader, "n_step_bins", 10)

            idx, _ = select_ala2_subset_phi_psi(dataset=dataset, limit=int(limit), seed=seed, pdb_path=pdb_path,
                scan_size=int(scan_size), n_bins_phi_psi = n_bins_phi_psi, n_bins_dphi_dpsi = n_bins_dphi_dpsi,
                min_per_state_bin = min_per_state_bin, barrier_q_lo = barrier_q_lo, barrier_q_hi = barrier_q_hi, n_step_bins = n_step_bins
            )

            dataset = Subset(dataset, idx.tolist())

    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=g)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.dataloader.batch_size,
        shuffle=cfg.dataloader.train_shuffle,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.dataloader.batch_size,
        shuffle=cfg.dataloader.val_shuffle,
    )

    return train_loader, val_loader
