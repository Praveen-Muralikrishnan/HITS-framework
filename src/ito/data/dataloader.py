import torch, pytorch_lightning as pl
from torch.utils.data import random_split, Subset
from torch_geometric.loader import DataLoader
from hydra.utils import instantiate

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
        idx = torch.randperm(len(dataset), generator=g)[:limit]  # random subset
        # If you prefer the first N deterministically: idx = torch.arange(limit)
        dataset = Subset(dataset, idx)
    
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
