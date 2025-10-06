import os
import numpy as np
import torch
import mdtraj as md
import mdshare
import parmed as pmd
from itertools import combinations
from omegaconf import DictConfig
import datetime
from torch_geometric.data import Batch, Data
from scipy.spatial.transform import Rotation as R

### Added on 09/04/2025 by Praveen

# def atom_key_pdb(a):
#     # unique identifier for an atom
#     return (a.residue.number, a.residue.name.strip(), a.name.strip())

# def atom_key_parm(a):
#     # unique identifier for an atom
#     return (a.residue.number + 1, a.residue.name.strip(), a.name.strip())

# def build_prmtop_to_pdb_map(prmtop_file, pdb_file, ignore_hydrogens=True):
#     parm = pmd.load_file(prmtop_file)
#     pdb  = pmd.load_file(pdb_file)

#     # Filter out hydrogens if needed
#     prmtop_atoms = [a for a in parm.atoms if not (ignore_hydrogens and a.atomic_number == 1)]
#     pdb_atoms    = [a for a in pdb.atoms  if not (ignore_hydrogens and a.atomic_number == 1)]

#     if len(prmtop_atoms) != len(pdb_atoms):
#         raise ValueError("Number of heavy atoms doesn't match between PRMTOP and PDB!")

#     # Build lookup from (resid, resname, atomname) → prmtop index
#     lookup = {}
#     for i, a in enumerate(prmtop_atoms):
#         lookup.setdefault(atom_key_parm(a), []).append(i)

#     mapping = []
#     for a in pdb_atoms:
#         k = atom_key_pdb(a)
#         if k not in lookup or not lookup[k]:
#             raise ValueError(f"No match found for {k} in PRMTOP")
#         mapping.append(lookup[k].pop(0))

#     # mapping[i] = prmtop index of the i-th PDB atom
#     return torch.tensor(mapping, dtype=torch.long)

### Added on 09/22/2025 by Praveen

def build_ordering(prmtop_file, pdb_file, ignore_hydrogens=None):
    """
    Returns a list of FULL PRMTOP atom indices arranged in PDB order (heavy-only if requested).
    """
    prm = pmd.load_file(prmtop_file)
    pdb = pmd.load_file(pdb_file)

    def is_heavy(a): 
        return a.atomic_number != 1 or not ignore_hydrogens

    # PRMTOP: index heavy atoms by (resSeq(1-based), resName, atomName)
    bins = {}
    for a in prm.atoms:
        if not is_heavy(a): continue
        key = (a.residue.number + 1, a.residue.name.strip(), a.name.strip())
        bins.setdefault(key, []).append(a.idx)
        
    order = []
    for a in pdb.atoms:
        if not is_heavy(a): continue
        key = (a.residue.number, a.residue.name.strip(), a.name.strip())
        lst = bins.get(key)
        if not lst:
            raise ValueError(f"No match for {key}")
        order.append(lst.pop(0))

    return order  # PRMTOP full indices, in PDB order

def get_trajs(seq, pdbname=None, xtcname=None, runs=None, path=None, scale=False, interval=None):
#     print('Scale is', scale)
    if xtcname is None:
        xtcname = seq
    if pdbname is None:
        pdbname = seq
    
    topology = f"{path}/{pdbname}.pdb"

    if runs:
        filenames = [os.path.join(path, f"{xtcname}-run{i+1}.xtc") for i in range(runs)]
        traj = [md.load_xtc(fn, topology) for fn in filenames]
        traj.superpose(traj, 0)
        traj = [t.center_coordinates().xyz for t in traj]
        traj = np.concatenate(traj, axis=0)
        
    else:
        filename = os.path.join(path, f"{xtcname}.xtc")
        traj = md.load_xtc(filename, topology)
        traj.superpose(traj, 0)
        traj = traj.center_coordinates().xyz
    
    if interval:
        traj = traj[::interval,:,:]

    std = float(traj.std())
#         print("Standard deviation used for scaling:", std)
    if scale:
        traj = traj / std    
        
    return traj, std

def get_ala2_trajs(path=None, scale=False):
    print('Scale is', scale)
    filenames = download_ala2_trajs(path)
    topology = mdshare.fetch("alanine-dipeptide-nowater.pdb", path)
    trajs = [md.load_xtc(fn, topology) for fn in filenames]
    trajs = [t.center_coordinates().xyz for t in trajs]
    trajs = np.concatenate(trajs, axis=0)

    if scale:
        std = 0.1661689
        trajs = [t / std for t in trajs]
    
    print('trajs got successfully')

    return trajs

def get_ala2_trajs_ito(path=None, scale=False):
    
    print('Scale is', scale)
    filenames = download_ala2_trajs(path)

    topology = mdshare.fetch("alanine-dipeptide-nowater.pdb", path)
    trajs = [md.load_xtc(fn, topology) for fn in filenames]
    trajs = [t.center_coordinates().xyz for t in trajs]
#     print('Trajs len: {}'.format(len(trajs)))

    if scale:
        std = 0.1661689
        trajs = [t / std for t in trajs]

    return trajs


def download_ala2_trajs(path="."):
    if not path:
        path = "data/ala2/"
    if not os.path.exists(path):
        print(f"downloading alanine-dipeptide dataset to {path} ...")
#     print(path)
    filenames = [
        os.path.join(f"alanine-dipeptide-{i}-250ns-nowater.xtc") for i in range(3)
    ]
    local_filenames = [
        mdshare.fetch(
            filename,
            working_directory=path,
        )
        for filename in filenames
    ]
    
    return local_filenames

def get_ala2_atom_numbers(distinguish=True):
    # fmt: off
    ALA2ATOMNUMBERS = [1, 6, 1, 1, 6, 8, 7, 1, 6, 1, 6, 1, 1, 1, 6, 8, 7, 1, 6, 1, 1, 1]
    # fmt: on
    atom_numbers = torch.tensor(  # pylint: disable=not-callable
        list(range(len(ALA2ATOMNUMBERS))) if not distinguish else ALA2ATOMNUMBERS,
        dtype=torch.long,
    )
#     print('Atom numbers in get_ala2_atom_numbers: '.format(atom_numbers))
    return atom_numbers

# def get_atom_numbers(parm, distinguish=True, ignore_hydrogens=True):
    
#     atoms = parm.atoms
#     if ignore_hydrogens:
#         atoms = [a for a in atoms if a.atomic_number != 1]

#     if distinguish is True:
#         return torch.tensor([a.atomic_number for a in atoms], dtype=torch.long)
#     else:
#         return torch.tensor(list(range(len(atoms))), dtype=torch.long)

### Added on 09/22/2025 by Praveen

def get_atom_numbers(parm, ordering=None, ignore_hydrogens=True, distinguish=True):
    """
    Atomic numbers (Z) in desired order. If distinguish=False, return 0..N-1 indices instead.
    """
    def is_heavy(a): return a.atomic_number != 1 or not ignore_hydrogens

    if ordering is not None:
        # Use PRMTOP full indices in desired order, then filter (if needed)
        indices = [i for i in ordering if is_heavy(parm.atoms[i])]
        atoms   = [parm.atoms[i] for i in indices]
    else:
        # Fallback: PRMTOP order with optional H filter
        atoms = [a for a in parm.atoms if is_heavy(a)]

    if not distinguish:
        return torch.arange(len(atoms), dtype=torch.long)

    return torch.tensor([a.atomic_number for a in atoms], dtype=torch.long)

def get_ala2_top(root):
#     path = os.path.join(root, "data/ala2")
    topology = mdshare.fetch("alanine-dipeptide-nowater.pdb", root)
    top = md.load(topology).topology
#     print('Topology: {}'.format(top))
    return top

# def get_incidence_matrix(structure, ignore_hydrogens, include_nonbond):

#     def is_hydrogen(atom):
#         return atom.name.startswith("H")

#     atom_mapping = {}
#     filtered_atoms = [atom for atom in structure.atoms if not (ignore_hydrogens and is_hydrogen(atom))]
#     for new_idx, atom in enumerate(filtered_atoms):
#         atom_mapping[atom.idx] = new_idx

#     def filter_hyperedges(hyperedges):
#         return [tuple(atom_mapping[a.idx] for a in edge) for edge in hyperedges if all(a.idx in atom_mapping for a in edge)]

#     bonds = filter_hyperedges([(b.atom1, b.atom2) for b in structure.bonds])
#     angles = filter_hyperedges([(a.atom1, a.atom2, a.atom3) for a in structure.angles])
#     dihedrals = filter_hyperedges([(d.atom1, d.atom2, d.atom3, d.atom4) for d in structure.dihedrals])

#     num_atoms = len(filtered_atoms)
#     bond_matrix = torch.zeros((num_atoms, len(bonds)), dtype=int)
#     angle_matrix = torch.zeros((num_atoms, len(angles)), dtype=int)
#     dihedral_matrix = torch.zeros((num_atoms, len(dihedrals)), dtype=int)

#     for j, (i, k) in enumerate(bonds):
#         bond_matrix[i, j] = 1
#         bond_matrix[k, j] = 1
#     for j, (i, j2, k) in enumerate(angles):
#         angle_matrix[i, j] = 1
#         angle_matrix[j2, j] = 1
#         angle_matrix[k, j] = 1
#     for j, (i, j2, k, l) in enumerate(dihedrals):
#         dihedral_matrix[i, j] = 1
#         dihedral_matrix[j2, j] = 1
#         dihedral_matrix[k, j] = 1
#         dihedral_matrix[l, j] = 1

#     if include_nonbond:
#         bonded_pairs = {tuple(sorted((b.atom1.idx, b.atom2.idx))) for b in structure.bonds}
#         selected_atoms = [a for a in structure.atoms if not (ignore_hydrogens and is_hydrogen(a))]
#         nonbond_pairs = []
#         for a1, a2 in combinations(selected_atoms, 2):
#             idx_pair = tuple(sorted((a1.idx, a2.idx)))
#             if idx_pair not in bonded_pairs:
#                 if a1.idx in atom_mapping and a2.idx in atom_mapping:
#                     nonbond_pairs.append((atom_mapping[a1.idx], atom_mapping[a2.idx]))
#         nonbond_matrix = torch.zeros((num_atoms, len(nonbond_pairs)), dtype=int)
#         for j, (i, k) in enumerate(nonbond_pairs):
#             nonbond_matrix[i, j] = 1
#             nonbond_matrix[k, j] = 1
#         return torch.cat([bond_matrix, nonbond_matrix, angle_matrix, dihedral_matrix], axis=1)

#     return torch.cat([bond_matrix, angle_matrix, dihedral_matrix], axis=1)


# def pad_tensor(tensor, target_size):
#     current_size = tensor.shape[1]
#     if current_size < target_size:
#         pad = torch.zeros((tensor.shape[0], target_size - current_size), dtype=tensor.dtype)
#         return torch.cat([tensor, pad], axis=1)
#     return tensor


# def features_from_prmtop(parm,     
#                          include: dict | None = None,
#                          ignore_hydrogens: bool = True):

#     def is_heavy(atom): return not atom.name.startswith("H")

#     bond_data, angle_data, dihedral_data, nonbond_data, atom_type_info = [], [], [], [], []
#     bonded_pairs = set()

#     for bond in parm.bonds:
#         if include.get("bond", True) and (not ignore_hydrogens or (is_heavy(bond.atom1) and is_heavy(bond.atom2))):
#             bond_data.append([bond.type.k, bond.type.req])
#             bonded_pairs.add(tuple(sorted((bond.atom1.idx, bond.atom2.idx))))

#     selected_atoms = [a for a in parm.atoms if not (ignore_hydrogens and a.name.startswith("H"))]
#     if include.get("nonbond", True):
#         for atom1, atom2 in combinations(selected_atoms, 2):
#             idx_pair = tuple(sorted((atom1.idx, atom2.idx)))
#             if idx_pair not in bonded_pairs:
#                 sigma = (atom1.sigma + atom2.sigma) / 2
#                 epsilon = (atom1.epsilon * atom2.epsilon) ** 0.5
#                 qprod = atom1.charge * atom2.charge
#                 nonbond_data.append([sigma, epsilon, qprod])

#     for angle in parm.angles:
#         if include.get("angle", True) and (not ignore_hydrogens or all(is_heavy(a) for a in (angle.atom1, angle.atom2, angle.atom3))):
#             angle_data.append([angle.type.k, angle.type.theteq])
#     for dih in parm.dihedrals:
#         if include.get("dihedral", True) and (not ignore_hydrogens or all(is_heavy(a) for a in (dih.atom1, dih.atom2, dih.atom3, dih.atom4))):
#             dihedral_data.append([dih.type.phi_k, dih.type.phase, dih.type.per])
#     if include.get("node", True):
#         for atom in selected_atoms:
#             atom_type_info.append([atom.sigma, atom.epsilon, atom.atomic_number, atom.charge])

#     bond_tensor = torch.tensor(bond_data, dtype=torch.float32) if bond_data else torch.zeros((0, 2))
#     nonbond_tensor = torch.tensor(nonbond_data, dtype=torch.float32) if nonbond_data else torch.zeros((0, 3))
#     angle_tensor = torch.tensor(angle_data, dtype=torch.float32) if angle_data else torch.zeros((0, 2))
#     dihedral_tensor = torch.tensor(dihedral_data, dtype=torch.float32) if dihedral_data else torch.zeros((0, 3))
#     atom_type_tensor = torch.tensor(atom_type_info, dtype=torch.float32) if atom_type_info else torch.zeros((len(selected_atoms), 0))

#     max_dim = max(t.shape[1] for t in [bond_tensor, nonbond_tensor, angle_tensor, dihedral_tensor] if t.size(0) > 0)
#     bond_tensor = pad_tensor(bond_tensor, max_dim)
#     nonbond_tensor = pad_tensor(nonbond_tensor, max_dim)
#     angle_tensor = pad_tensor(angle_tensor, max_dim)
#     dihedral_tensor = pad_tensor(dihedral_tensor, max_dim)

#     return atom_type_tensor, bond_tensor, nonbond_tensor, angle_tensor, dihedral_tensor, {}

### Added by Praveen on 09/22/2025

def get_incidence_matrix(structure, ignore_hydrogens, include_nonbond, ordering=None):
    """
    structure: ParmEd Structure (from .prmtop)
    ordering:  list/1D tensor of FULL prmtop atom indices in PDB order (heavy-only).
               If None, defaults to prmtop order after H-filtering.
    """
    def is_H(a): return a.atomic_number == 1

    # kept full indices (apply heavy filter)
    kept_full = [a.idx for a in structure.atoms if not (ignore_hydrogens and is_H(a))]

    if ordering is None:
        ordering_used = kept_full
    else:
        kept = set(kept_full)
        ordering_used = [int(i) for i in (ordering.tolist() if hasattr(ordering, "tolist") else ordering) if i in kept]
        assert len(ordering_used) == len(kept_full), f"ordering and kept atoms differ. Shapes are {len(ordering_used)} {len(kept_full)}"

    # FULL idx -> node idx (node idx follows PDB order)
    full2node = {fid: nid for nid, fid in enumerate(ordering_used)}

    def map_edges(hyperedges):
        out = []
        for edge in hyperedges:
            full_ids = [a.idx for a in edge]
            if all(fid in full2node for fid in full_ids):
                out.append(tuple(full2node[fid] for fid in full_ids))
        return out

    # map bonded terms to node indices
    bonds     = map_edges([(b.atom1, b.atom2) for b in structure.bonds])
    angles    = map_edges([(a.atom1, a.atom2, a.atom3) for a in structure.angles])
    dihedrals = map_edges([(d.atom1, d.atom2, d.atom3, d.atom4) for d in structure.dihedrals])

    N = len(ordering_used)
    B, A, D = len(bonds), len(angles), len(dihedrals)
    bond_M     = torch.zeros((N, B), dtype=int)
    angle_M    = torch.zeros((N, A), dtype=int)
    dihedral_M = torch.zeros((N, D), dtype=int)

    for j, (i, k) in enumerate(bonds):                 bond_M[i, j] = 1; bond_M[k, j] = 1
    for j, (i, j2, k) in enumerate(angles):            angle_M[i, j] = 1; angle_M[j2, j] = 1; angle_M[k, j] = 1
    for j, (i, j2, k, l) in enumerate(dihedrals):      dihedral_M[i, j] = 1; dihedral_M[j2, j] = 1; dihedral_M[k, j] = 1; dihedral_M[l, j] = 1

    if include_nonbond:
        # exclude bonded FULL pairs
        bonded_full = {tuple(sorted((b.atom1.idx, b.atom2.idx))) for b in structure.bonds}

        # enumerate nonbond pairs in the SAME node order (PDB)
        nonbond_pairs = []
        for i in range(N):
            fi = ordering_used[i]
            for j in range(i+1, N):
                fj = ordering_used[j]
                if tuple(sorted((fi, fj))) not in bonded_full:
                    nonbond_pairs.append((i, j))

        NB = len(nonbond_pairs)
        nonbond_M = torch.zeros((N, NB), dtype=int)
        for j, (i, k) in enumerate(nonbond_pairs):     nonbond_M[i, j] = 1; nonbond_M[k, j] = 1

        return torch.cat([bond_M, nonbond_M, angle_M, dihedral_M], dim=1)

    return torch.cat([bond_M, angle_M, dihedral_M], dim=1)

def pad_tensor(tensor, target_size):
    if tensor.size(0) == 0:
        return torch.zeros((0, target_size), dtype=tensor.dtype)
    if tensor.shape[1] < target_size:
        pad = torch.zeros((tensor.shape[0], target_size - tensor.shape[1]), dtype=tensor.dtype)
        return torch.cat([tensor, pad], axis=1)
    return tensor

def features_from_prmtop(parm,
                         include: dict | None = None,
                         ignore_hydrogens: bool = True,
                         ordering=None):
    """
    Returns features aligned to PDB/XTC node order if `ordering` is provided.
    Node features follow PDB order; nonbond feature columns are enumerated
    identically to get_incidence_matrix (combinations over `ordering`).
    """
    if include is None:
        include = {"node": True, "bond": True, "angle": True, "dihedral": True, "nonbond": True}

    def is_H(a): return a.atomic_number == 1
    def is_heavy(a): return not is_H(a) if ignore_hydrogens else True

    kept_full = [a.idx for a in parm.atoms if is_heavy(a)]
    if ordering is None:
        ordering_used = kept_full
    else:
        kept = set(kept_full)
        ordering_used = [int(i) for i in (ordering.tolist() if hasattr(ordering, "tolist") else ordering) if i in kept]
        assert len(ordering_used) == len(kept_full)

    # Node order (PDB)
    nodes = [parm.atoms[i] for i in ordering_used]

    bond_data, angle_data, dihedral_data, nonbond_data, atom_type_info = [], [], [], [], []
    bonded_full = set()

    # Bonds/angles/dihedrals: keep PRMTOP enumeration, just filter heavy
    if include.get("bond", True):
        for b in parm.bonds:
            if is_heavy(b.atom1) and is_heavy(b.atom2):
                bond_data.append([b.type.k, b.type.req])
                bonded_full.add(tuple(sorted((b.atom1.idx, b.atom2.idx))))

    if include.get("angle", True):
        for a in parm.angles:
            if all(is_heavy(x) for x in (a.atom1, a.atom2, a.atom3)):
                angle_data.append([a.type.k, a.type.theteq])

    if include.get("dihedral", True):
        for d in parm.dihedrals:
            if all(is_heavy(x) for x in (d.atom1, d.atom2, d.atom3, d.atom4)):
                dihedral_data.append([d.type.phi_k, d.type.phase, d.type.per])

    # Nonbond: enumerate pairs in the SAME node order as incidence
    if include.get("nonbond", True):
        N = len(ordering_used)
        for i in range(N):
            ai = parm.atoms[ordering_used[i]]
            for j in range(i+1, N):
                fj = ordering_used[j]
                if tuple(sorted((ordering_used[i], fj))) in bonded_full:
                    continue
                aj = parm.atoms[fj]
                sigma   = (ai.sigma + aj.sigma) / 2
                epsilon = (ai.epsilon * aj.epsilon) ** 0.5
                qprod   = ai.charge * aj.charge
                nonbond_data.append([sigma, epsilon, qprod])

    # Node features in node (PDB) order
    if include.get("node", True):
        for a in nodes:
            atom_type_info.append([a.sigma, a.epsilon, a.atomic_number, a.charge])

    # Tensors + padding
    bond_tensor     = torch.tensor(bond_data,     dtype=torch.float32) if bond_data     else torch.zeros((0, 2))
    nonbond_tensor  = torch.tensor(nonbond_data,  dtype=torch.float32) if nonbond_data  else torch.zeros((0, 3))
    angle_tensor    = torch.tensor(angle_data,    dtype=torch.float32) if angle_data    else torch.zeros((0, 2))
    dihedral_tensor = torch.tensor(dihedral_data, dtype=torch.float32) if dihedral_data else torch.zeros((0, 3))
    atom_type_tensor = torch.tensor(atom_type_info, dtype=torch.float32) if atom_type_info else torch.zeros((len(nodes), 0))

    non_empty = [t for t in (bond_tensor, nonbond_tensor, angle_tensor, dihedral_tensor) if t.size(0) > 0]
    max_dim = max((t.shape[1] for t in non_empty), default=0)

    bond_tensor     = pad_tensor(bond_tensor,     max_dim)
    nonbond_tensor  = pad_tensor(nonbond_tensor,  max_dim)
    angle_tensor    = pad_tensor(angle_tensor,    max_dim)
    dihedral_tensor = pad_tensor(dihedral_tensor, max_dim)

    # Optionally return names (handy sanity check)
    names = [a.name for a in nodes]

    return atom_type_tensor, bond_tensor, nonbond_tensor, angle_tensor, dihedral_tensor, names


## Class that properly updates the hyperedge indedx based on number of edge features (Not yet tested for multiple molecules case)
class HypergraphData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        
#         print('Inc function called:\t')
        if key == 'hyperedge_index':
            # row 0: node indices -> offset by num_nodes
            # row 1: hyperedge IDs -> offset by num_hyperedges
            return torch.tensor([[self.num_nodes], [self.edge_attr.size(0)]])
        else:
            return super().__inc__(key, value, *args, **kwargs)
#         return super().__inc__(key, value, *args, **kwargs)

def add_final_pos_to_batch(batch, final_positions, rot):
    final_positions = torch.tensor(final_positions, dtype=torch.float32)
    rot = torch.tensor(rot, dtype=torch.float32)
    final_positions = torch.matmul(final_positions, rot.T)
    batch.y = torch.tensor(final_positions)
    return batch

def get_cond_batch_pair(node_features, he_features, incidence_matrix, positions, t_phys, rot_train):

    if rot_train:
        positions, rotation = apply_random_rotation(positions)  # Assume output is still [1, N, 3]
        rotation = torch.tensor(rotation, dtype=torch.float32)
    else:
        rotation = torch.eye(3, dtype=torch.float32)

    t_phys_tensor = torch.ones((node_features.shape[0],), dtype=torch.float32) * t_phys

    hyperedge_index = incidence_to_hyperedge_index(incidence_matrix)  # Should return [2, E]

    data = HypergraphData(
#     data = Data(
        x=torch.tensor(positions),
        node_feat=node_features,
        t_phys=t_phys_tensor,
        hyperedge_index=hyperedge_index,
        edge_attr=he_features.clone(),
#         y=final_positions,
    )

    return data

def get_cond_batch_solo(node_features, he_features, incidence_matrix, positions, t_phys, final_positions, rot_train):

    if rot_train:
        positions, rotation = apply_random_rotation(positions)  # Assume output is still [1, N, 3]
        rotation = torch.tensor(rotation, dtype=torch.float32)
    else:
        rotation = torch.eye(3, dtype=torch.float32)

#   Only use the first (and only) graph in batch
    positions = positions[0]  # [N, 3]
    final_positions = torch.tensor(final_positions, dtype=torch.float32)
    final_positions = torch.matmul(final_positions, rotation.T)

    t_phys_tensor = torch.ones((node_features.shape[0],), dtype=torch.float32) * t_phys

    hyperedge_index = incidence_to_hyperedge_index(incidence_matrix)  # Should return [2, E]

    datalist = [
        HypergraphData(
            x=torch.tensor(positions[i]),  # pylint: disable=not-callable
#             atom_number=atom_numbers,  # pylint: disable=not-callable
            node_feat=node_features,
            t_phys=t_phys_tensor,
            hyperedge_index=hyperedge_index,
            edge_attr=he_features.clone(),
            y=torch.tensor(final_positions[i]),
    )
        for i in range(len(positions))
    ]
    data = Batch.from_data_list(datalist)

    return data

def get_batch_from_atom_numbers_and_position(atom_numbers, positions):
    if len(positions.shape) == 2: # single frame
        positions = positions[None,:]


    datalist = [
        Data(
            x=torch.tensor(positions[i]),  # pylint: disable=not-callable
            atom_number=atom_numbers,  # pylint: disable=not-callable
        )
        for i in range(len(positions))
    ]
    batch = Batch.from_data_list(datalist)
    return batch


def add_t_phys_to_batch(batch, t_phys):
    batch.t_phys = torch.ones_like(batch.atom_number) * t_phys
    return batch


def get_cond_batch(atom_numbers, positions, t_phys):
    batch = get_batch_from_atom_numbers_and_position(atom_numbers, positions)
    batch = add_t_phys_to_batch(batch, t_phys)
    return batch

def batch_to_tensor(batch):
#     poss = [data.x for data in batch.to_data_list()]
#         stop
    poss = [data.x for data in batch.to_data_list()]
    return torch.stack(poss)

def batch_to_numpy(batch):
    return batch_to_tensor(batch).cpu().numpy()

def get_timestamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def incidence_to_hyperedge_index(incidence_matrix):
    """
    Convert an incidence matrix to hyperedge_index format.

    Args:
        incidence_matrix (torch.Tensor): A binary incidence matrix of shape (num_nodes, num_hyperedges).

    Returns:
        torch.Tensor: hyperedge_index of shape (2, num_entries).
    """
    # Get the indices of non-zero entries in the incidence matrix
    hyperedge_indices, node_indices = torch.nonzero(incidence_matrix.T, as_tuple=True)
#     print(node_indices, hyperedge_indices)
    # Stack the indices to form the hyperedge_index
    hyperedge_index = torch.stack([node_indices, hyperedge_indices], dim=0)
    return hyperedge_index

def apply_random_rotation(positions):
    """
    Apply a random 3D rotation to the input positions.

    Args:
        positions (torch.Tensor): Shape (N, 3), where N is the number of atoms/nodes.

    Returns:
        rotated_positions (torch.Tensor): Rotated positions of the same shape.
        rotation_matrix (torch.Tensor): The applied 3x3 rotation matrix.
    """
    # Generate a random 3D rotation matrix
#     device = positions.device
    rot = R.random().as_matrix()  # Shape (3, 3)
    positions = torch.tensor(positions, dtype=torch.float32)
    rot = torch.tensor(rot, dtype=torch.float32)  # Convert to PyTorch tensor
#     rot = torch.tensor(rot, dtype=torch.float32, device=device)  # Convert to PyTorch tensor

    # Apply rotation to positions
    rotated_positions = torch.matmul(positions, rot.T)  # Rotate all points

    return rotated_positions, rot