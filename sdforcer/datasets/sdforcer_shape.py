import os
import numpy as np
import torch
import o_voxel
from ..modules import sparse as sp
from .flexi_dual_grid import FlexiDualGridDataset


class SDForcerShapeDataset(FlexiDualGridDataset):
    """
    Flexible dual grid dataset with the supervision used by the SDForcer shape VAE.

    In addition to the mesh and the dual grid, each instance provides:
        - edge_t: position (in [0, 1], from the low-coordinate end) of the surface crossing on each of the
          three edges owned by a voxel, and edge_count: the number of crossings on that edge
          (written by `data_toolkit/dual_grid.py`);
        - corner_sdf: truncated signed distance at the 8 voxel corners, normalized by the truncation
          distance (written by `data_toolkit/dual_sdf.py`, data_dir key `dual_sdf`).

    Args:
        roots (str): path to the dataset
        resolution (int): resolution of the voxel grid
        max_active_voxels (int): maximum number of active voxels
        max_num_faces (int): maximum number of mesh faces
        min_aesthetic_score (float): minimum aesthetic score of the instances to be included in the dataset
    """

    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        metadata = metadata[metadata['dual_sdf_converted'] == True]
        stats['Dual SDF Converted'] = len(metadata)
        return metadata, stats

    def read_dual_grid(self, root, instance):
        coords, attr = o_voxel.io.read_vxz(os.path.join(root, f'{instance}.vxz'), num_threads=4)
        vertices = sp.SparseTensor(
            (attr['vertices'] / 255.0).float(),
            torch.cat([torch.zeros_like(coords[:, 0:1]), coords], dim=-1),
        )
        intersected = vertices.replace(torch.cat([
            attr['intersected'] % 2,
            attr['intersected'] // 2 % 2,
            attr['intersected'] // 4 % 2,
        ], dim=-1).bool())
        edge_t = vertices.replace((attr['edge_t'] / 255.0).float())
        edge_count = vertices.replace(attr['edge_count'].float())
        return {'vertices': vertices, 'intersected': intersected, 'edge_t': edge_t, 'edge_count': edge_count}

    def read_dual_sdf(self, root, instance, vertices: sp.SparseTensor):
        with np.load(os.path.join(root, f'{instance}.npz'), allow_pickle=False) as data:
            coords = torch.from_numpy(data['coords'].astype(np.int32))
            corner_sdf = torch.from_numpy(data['vertex_sdf'].astype(np.float32))
        if not torch.equal(coords, vertices.coords[:, 1:].int()):
            raise ValueError(f'dual_sdf coords do not match the dual grid for {instance}')
        return {'corner_sdf': vertices.replace(corner_sdf)}

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
        pack.update(self.read_dual_sdf(root['dual_sdf'], instance, pack['vertices']))
        return pack
