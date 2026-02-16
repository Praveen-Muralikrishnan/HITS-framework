import os
import mdshare
import mdtraj as md
import numpy as np
import torch
from torch.utils import data
from torch_geometric.data import Data as GeometricData
# from ito import utils
from data.utils import (
    get_ala2_trajs_ito,
    get_ala2_atom_numbers,
    get_cond_batch
)

class StochasticLaggedDataset(data.Dataset):
    def __init__(self, trajs, max_lag, fixed_lag=False):
        self.max_lag = max_lag
        print(max_lag)
        print(trajs[0].shape)
        trajs = [traj for traj in trajs if len(traj) > max_lag]
        self.data = np.concatenate(trajs)
        self.data0_idx = np.zeros(len(self.data) - max_lag * len(trajs), dtype=int)
        self.fixed_lag = fixed_lag

        l = 0
        l0 = 0
        for traj in trajs:
            dl = len(traj)
            dl0 = len(traj) - max_lag
            self.data0_idx[l0 : l0 + dl0] = range(l, l + dl0)
            l += dl
            l0 += dl0

    def __len__(self):
        return len(self.data0_idx)

    def __getitem__(self, idx):
        log_lag = np.random.uniform(0, np.log(self.max_lag))
        lag = int(np.floor(np.exp(log_lag)))

        if self.fixed_lag:
            lag = self.max_lag
#         print(f"idx: {idx}, type of idx: {type(idx)}")
        data0_idx = self.data0_idx[idx]
        data0 = self.data[data0_idx]
        datat = self.data[data0_idx + lag]

        return self.process(data0, datat, lag)

    def process(self, x0, xt, t):
        raise NotImplementedError


class ALA2Dataset(StochasticLaggedDataset):
    def __init__(
        self, max_lag, distinguish=True, scale=False, fixed_lag=False, path=None
    ):
        self.atom_numbers = get_ala2_atom_numbers(distinguish=distinguish)
#         print('Atom numbers:{}'.format(self.atom_numbers))
        trajs = get_ala2_trajs_ito(path, scale)

        super().__init__(trajs, max_lag, fixed_lag=fixed_lag)

    def process(self, x0, xt, t):
        batch_0 = get_cond_batch(self.atom_numbers, x0, t)
        batch_t = get_cond_batch(self.atom_numbers, xt, t)
#         print('Physical time t: ',t)
        return {"batch_0": batch_0, "batch_t": batch_t}

