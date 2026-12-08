import os
import sys
import importlib
import argparse
import pandas as pd
import numpy as np
import torch
import pickle
import cumesh
import o_voxel
from scipy import ndimage
from easydict import EasyDict as edict
from functools import partial


# Voxel corner offsets in marching-cubes order (the order of `vertex_sdf`).
CORNER_OFFSETS = torch.tensor([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=torch.int32)
DUAL_SDF_FORMAT = 'dual_sdf_v2'


def load_mesh(mesh_dump_root, sha256):
    with open(os.path.join(mesh_dump_root, 'mesh_dumps', f'{sha256}.pickle'), 'rb') as f:
        dump = pickle.load(f)
    start = 0
    vertices = []
    faces = []
    for obj in dump['objects']:
        if obj['vertices'].size == 0 or obj['faces'].size == 0:
            continue
        vertices.append(obj['vertices'])
        faces.append(obj['faces'] + start)
        start += len(obj['vertices'])
    vertices = torch.from_numpy(np.concatenate(vertices, axis=0)).float()
    faces = torch.from_numpy(np.concatenate(faces, axis=0)).long()
    vertices_min = vertices.min(dim=0)[0]
    vertices_max = vertices.max(dim=0)[0]
    center = (vertices_min + vertices_max) / 2
    scale = 0.99999 / (vertices_max - vertices_min).max()
    vertices = (vertices - center) * scale
    assert torch.all(vertices >= -0.5) and torch.all(vertices <= 0.5), 'vertices out of range'
    return vertices, faces


def corner_tsdf(bvh, coords, res, truncation_distance):
    """
    Truncated signed distance at the 8 corners of each active voxel, normalized to [-1, 1].

    The unsigned distance is evaluated on the full (res + 1)^3 corner grid. Grid points closer to the surface
    than one voxel are marked occupied; the empty region connected to the grid corner is the outside, and
    distances of all other points are negated (pseudo sign, no winding-number correction).
    """
    grid_res = res + 1
    axis = torch.linspace(-0.5, 0.5, grid_res, device='cuda')
    points = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(-1, 3).contiguous()
    udf, _, _ = bvh.unsigned_distance(points, return_uvw=False)
    udf = udf.view(grid_res, grid_res, grid_res)
    del points

    labels, _ = ndimage.label((udf >= 1.0 / res).cpu().numpy())
    outside = labels == labels[0, 0, 0] if labels[0, 0, 0] > 0 else np.zeros_like(labels, dtype=bool)
    inside = torch.from_numpy(~outside).cuda()
    sdf = udf.clone()
    sdf[inside & (sdf > 0)] *= -1

    corners = coords.to(device='cuda', dtype=torch.int64)[:, None, :] + CORNER_OFFSETS.to(device='cuda', dtype=torch.int64)[None]
    values = sdf[corners[..., 0], corners[..., 1], corners[..., 2]].cpu()
    return torch.clamp(values / truncation_distance, -1.0, 1.0)


def _dual_sdf_mesh(file, metadatum, mesh_dump_root, dual_grid_root, root):
    sha256 = metadatum['sha256']
    try:
        pack = {'sha256': sha256}
        bvh = None
        for res in opt.resolution:
            output_path = os.path.join(root, f'dual_sdf_{res}', f'{sha256}.npz')
            if os.path.exists(output_path):
                pack[f'dual_sdf_converted_{res}'] = True
                pack[f'dual_sdf_size_{res}'] = -1
                continue

            coords, _ = o_voxel.io.read_vxz(os.path.join(dual_grid_root, f'dual_grid_{res}', f'{sha256}.vxz'), num_threads=4)
            if bvh is None:
                bvh = cumesh.cuBVH(*[x.cuda() for x in load_mesh(mesh_dump_root, sha256)])
            truncation_distance = opt.truncation_voxels / res
            vertex_sdf = corner_tsdf(bvh, coords, res, truncation_distance)

            np.savez_compressed(
                output_path,
                coords=coords.cpu().numpy().astype(np.int32),
                vertex_sdf=vertex_sdf.numpy().astype(np.float32),
                corner_offsets=CORNER_OFFSETS.numpy(),
                truncation_distance=np.array(truncation_distance, dtype=np.float32),
                dual_sdf_format=np.array(DUAL_SDF_FORMAT),
            )
            pack[f'dual_sdf_converted_{res}'] = True
            pack[f'dual_sdf_size_{res}'] = int(coords.shape[0])
            torch.cuda.empty_cache()

        return pack
    except Exception as e:
        print(f'Error processing {sha256}: {e}')
        return {'sha256': sha256, 'error': str(e)}


if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')

    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--mesh_dump_root', type=str, default=None,
                        help='Directory to load mesh dumps')
    parser.add_argument('--dual_grid_root', type=str, default=None,
                        help='Directory to load dual grids')
    parser.add_argument('--dual_sdf_root', type=str, default=None,
                        help='Directory to save dual SDFs')
    parser.add_argument('--truncation_voxels', type=float, default=4.0,
                        help='Truncation distance in voxels')
    parser.add_argument('--filter_low_aesthetic_score', type=float, default=None,
                        help='Filter objects with aesthetic score lower than this value')
    parser.add_argument('--instances', type=str, default=None,
                        help='Instances to process')
    dataset_utils.add_args(parser)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--resolution', type=str, default=512)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_workers', type=int, default=0)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))
    opt.resolution = [int(x) for x in str(opt.resolution).split(',')]
    opt.mesh_dump_root = opt.mesh_dump_root or opt.root
    opt.dual_grid_root = opt.dual_grid_root or opt.root
    opt.dual_sdf_root = opt.dual_sdf_root or opt.root

    for res in opt.resolution:
        os.makedirs(os.path.join(opt.dual_sdf_root, f'dual_sdf_{res}', 'new_records'), exist_ok=True)

    # get file list
    if not os.path.exists(os.path.join(opt.root, 'metadata.csv')):
        raise ValueError('metadata.csv not found')
    metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv')).set_index('sha256')
    if os.path.exists(os.path.join(opt.root, 'aesthetic_scores', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.root, 'aesthetic_scores', 'metadata.csv')).set_index('sha256'))
    if os.path.exists(os.path.join(opt.mesh_dump_root, 'mesh_dumps', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.mesh_dump_root, 'mesh_dumps', 'metadata.csv')).set_index('sha256'))
    for res in opt.resolution:
        for name, root in (('dual_grid', opt.dual_grid_root), ('dual_sdf', opt.dual_sdf_root)):
            path = os.path.join(root, f'{name}_{res}', 'metadata.csv')
            if os.path.exists(path):
                sub_metadata = pd.read_csv(path).set_index('sha256')
                sub_metadata = sub_metadata.rename(columns={f'{name}_converted': f'{name}_converted_{res}', f'{name}_size': f'{name}_size_{res}'})
                metadata = metadata.combine_first(sub_metadata[[f'{name}_converted_{res}', f'{name}_size_{res}']])
    metadata = metadata.reset_index()
    if opt.instances is None:
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata['aesthetic_score'] >= opt.filter_low_aesthetic_score]
        metadata = metadata[metadata['mesh_dumped'] == True]
        mask = np.zeros(len(metadata), dtype=bool)
        for res in opt.resolution:
            if f'dual_grid_converted_{res}' not in metadata.columns:
                continue
            todo = metadata[f'dual_grid_converted_{res}'] == True
            if f'dual_sdf_converted_{res}' in metadata.columns:
                todo &= metadata[f'dual_sdf_converted_{res}'] != True
            mask |= todo.to_numpy()
        metadata = metadata[mask]
    else:
        if os.path.exists(opt.instances):
            with open(opt.instances, 'r') as f:
                instances = f.read().splitlines()
        else:
            instances = opt.instances.split(',')
        metadata = metadata[metadata['sha256'].isin(instances)]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]

    print(f'Processing {len(metadata)} objects...')

    # process objects
    func = partial(_dual_sdf_mesh, root=opt.dual_sdf_root, mesh_dump_root=opt.mesh_dump_root, dual_grid_root=opt.dual_grid_root)
    dual_sdfs = dataset_utils.foreach_instance(metadata, None, func, max_workers=opt.max_workers, no_file=True, desc='Dual SDF')
    if 'error' in dual_sdfs.columns:
        errors = dual_sdfs[dual_sdfs[f'error'].notna()]
        with open('errors.txt', 'w') as f:
            f.write('\n'.join(errors['sha256'].tolist()))
    for res in opt.resolution:
        if f'dual_sdf_converted_{res}' in dual_sdfs.columns:
            dual_sdf_metadata = dual_sdfs[dual_sdfs[f'dual_sdf_converted_{res}'] == True]
            if len(dual_sdf_metadata) > 0:
                dual_sdf_metadata = dual_sdf_metadata[['sha256', f'dual_sdf_converted_{res}', f'dual_sdf_size_{res}']]
                dual_sdf_metadata = dual_sdf_metadata.rename(columns={f'dual_sdf_converted_{res}': 'dual_sdf_converted', f'dual_sdf_size_{res}': 'dual_sdf_size'})
                dual_sdf_metadata.to_csv(os.path.join(opt.dual_sdf_root, f'dual_sdf_{res}', 'new_records', f'part_{opt.rank}.csv'), index=False)
