import os
import mdshare
import mdtraj as md
import numpy as np
import torch
from torch.utils import data
from torch_geometric.data import Data as GeometricData
# from ito import utils
from ito.data.utils import (
    get_ala2_trajs_ito,
    get_ala2_atom_numbers,
    get_cond_batch
)

class StochasticLaggedDataset(data.Dataset):
    def __init__(self, trajs, max_lag, fixed_lag=False, presample_lags = True, seed=42):
        self.max_lag = max_lag
        trajs = [traj for traj in trajs if len(traj) > max_lag]
        self.data = np.concatenate(trajs)
        self.data0_idx = np.zeros(len(self.data) - max_lag * len(trajs), dtype=int)
        self.fixed_lag = fixed_lag
        self.presample_lags = presample_lags

        l = 0
        l0 = 0
        for traj in trajs:
            dl = len(traj)
            dl0 = len(traj) - max_lag
            self.data0_idx[l0 : l0 + dl0] = range(l, l + dl0)
            l += dl
            l0 += dl0
        
        if self.presample_lags:
            self._rng = np.random.default_rng(seed)
            self.lags = self._make_lags()
        else:
            self.lags = None
    
    def _make_lags(self) -> np.ndarray:
        
        n = len(self.data0_idx)
         # If fixed_lag, lock everything to max_lag
        if self.fixed_lag:
            return np.full(n, self.max_lag, dtype=int)

        # Guard against max_lag <= 1
        if self.max_lag <= 1:
            return np.ones(n, dtype=int)
        
        log_lag = self._rng.uniform(0, np.log(self.max_lag), size=n)
        lags = np.floor(np.exp(log_lag)).astype(int)
        
        # Make it explicit + safe
        lags = np.clip(lags, 1, self.max_lag)
        return lags
    
    def __len__(self):
        return len(self.data0_idx)

    def __getitem__(self, idx):
        
        if self.presample_lags:
            lag = int(self.lags[idx])
            
        else:
            log_lag = np.random.uniform(0, np.log(self.max_lag))
            lag = int(np.floor(np.exp(log_lag)))

            if self.fixed_lag:
                lag = self.max_lag
                
        data0_idx = self.data0_idx[idx]
        data0 = self.data[data0_idx]
        datat = self.data[data0_idx + lag]

        return self.process(data0, datat, lag)

    def process(self, x0, xt, t):
        raise NotImplementedError


class ALA2Dataset(StochasticLaggedDataset):
    def __init__(
        self, max_lag, distinguish=True, scale=False, fixed_lag=False, path=None, seed: int = 42, presample_lags: bool = True
    ):
        self.atom_numbers = get_ala2_atom_numbers(distinguish=distinguish)
#         print('Atom numbers:{}'.format(self.atom_numbers))
        trajs = get_ala2_trajs_ito(path, scale)

        super().__init__(trajs, max_lag, fixed_lag=fixed_lag, presample_lags=presample_lags, seed=seed)

    def process(self, x0, xt, t):
        batch_0 = get_cond_batch(self.atom_numbers, x0, t)
        batch_t = get_cond_batch(self.atom_numbers, xt, t)
#         print('Physical time t: ',t)
        return {"batch_0": batch_0, "batch_t": batch_t}

