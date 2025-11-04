import torch, pytorch_lightning as pl
from torch.utils.data import random_split, Subset
from torch_geometric.loader import DataLoader
from hydra.utils import instantiate

# Optional zstd (graceful fallback)
try:
    import zstandard as zstd  # type: ignore
    have_zstd = True
    print('Have zstd!')
except Exception:
    have_zstd = False

def get_dataloaders(cfg):
    """
    Instantiate dataset and return train/val dataloaders using Hydra config.
    """
    
    if cfg.dataloader.load_pkl is False:
        
        print('No pkl file loaded. Instantiating dataset class...')
        dataset = instantiate(cfg.data, _convert_="all")
        if cfg.dataloader.save_pkl is True:
            print('Saving pkl file from the instantiated dataset...')
            save_full_dataset(dataset, f"pkl_data/{cfg.dataloader.pkl_name}.pkl.zst", compress=True)
    else:
        print(f'Loading the pkl file {cfg.dataloader.pkl_name}.pkl.zst ...')
        dataset = load_full_dataset(f"pkl_data/{cfg.dataloader.pkl_name}.pkl.zst")
        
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

# --- add these to your dataset class ---
import os
import pickle
from pathlib import Path

def save_full_dataset(
    self,
    path: str | os.PathLike,
    *,
    compress: bool = True,
    zstd_level: int = 12,
) -> None:
    """
    Save the entire dataset (trajectories, features, incidence, stats, etc.)
    to a single file. Tensors are moved to CPU first.

    Parameters
    ----------
    path : str | PathLike
        Output file path (e.g., "dataset.pkl" or "dataset.pkl.zst").
    compress : bool
        If True and zstandard is available, write a .zst-compressed pickle.
    zstd_level : int
        Zstandard compression level (higher = smaller/slower).
    """

    def _to_cpu(obj):
        """Recursively move tensors to CPU; leave other types unchanged."""
        import torch
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu()
        if isinstance(obj, (list, tuple)):
            return obj.__class__(_to_cpu(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _to_cpu(v) for k, v in obj.items()}
        return obj

    def _is_serializable(v):
        """Conservatively allow common serializable types; tensors handled above."""
        import numpy as np
        from pathlib import Path
        allowed = (str, int, float, bool, type(None), Path)
        return (
            isinstance(v, allowed)
            or isinstance(v, (list, tuple, dict))
            or isinstance(v, np.ndarray)
        )

    # Build a clean state dict by filtering __dict__ (skip callables/unpicklables)
    raw_state = {}
    for k, v in self.__dict__.items():
        if callable(v):
            continue
        try:
            # Quick reject of known problematic objects (file handles, generators, modules)
            import types, io
            bad = (types.ModuleType, types.GeneratorType, io.IOBase)
            if isinstance(v, bad):
                continue
        except Exception:
            pass
        if _is_serializable(v):
            raw_state[k] = v

    state_cpu = _to_cpu(raw_state)

    payload = {
        "format_version": 1,
        "class_name": self.__class__.__name__,
        "module": self.__class__.__module__,
        # If you store a config object, we try to save it as a plain dict if possible
        "config": getattr(self, "config", None),
        "state": state_cpu,
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if compress and have_zstd:
        import zstandard as zstd  # type: ignore
        with path.open("wb") as f:
            with zstd.ZstdCompressor(level=zstd_level).stream_writer(f) as w:
                pickle.dump(payload, w, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_full_dataset(
    path: str | os.PathLike,
    *,
    map_to_cpu: bool = True,
):
    """
    Load a dataset object saved via `save_full_dataset` (module-level free function).
    Reconstructs the original class from the saved payload.
    """
    import pickle
    from pathlib import Path
    from importlib import import_module

    # Optional zstd (graceful fallback)
    try:
        import zstandard as zstd  # type: ignore
        have_zstd = True
    except Exception:
        have_zstd = False

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix == ".zst" and have_zstd:
        with path.open("rb") as f:
            with zstd.ZstdDecompressor().stream_reader(f) as r:
                payload = pickle.load(r)
    else:
        with path.open("rb") as f:
            payload = pickle.load(f)

    if payload.get("format_version") != 1:
        raise ValueError("Unknown dataset snapshot version.")

    # Recreate the class that was saved
    saved_module = payload.get("module")
    saved_class = payload.get("class_name")
    if not saved_module or not saved_class:
        raise ValueError("Snapshot missing class metadata.")

    mod = import_module(saved_module)
    SavedCls = getattr(mod, saved_class)

    # Create an uninitialized instance and attach state
    obj = SavedCls.__new__(SavedCls)  # bypass __init__
    state = payload["state"]
    obj.__dict__.update(state)

    # Rebuild ephemeral helpers (e.g., RNG)
    import numpy as np
    obj._rng = np.random.default_rng()

    # If you ever saved CUDA tensors (you shouldn’t), you could walk and .cpu() here.
    # (The saver should have already moved to CPU.)

    return obj


