"""
Shape reconstruction with the SDForcer VAE: mesh -> O-Voxel dual grid + corner distances -> encoder -> latent ->
decoder -> mesh extraction (intersection parity repair, small-loop filling) -> post-processing -> mesh file.

Post-processing (`sdforcer.pipelines.pixal3d_sdforcer.mesh.clean_mesh`, the geometry part of the image-to-3D GLB
export): narrow-band remeshing with partial projection back to the decoded surface, Taubin smoothing,
removal of duplicate faces / non-manifold edges / small floating components, simplification.

    python example_recon.py --input assets/example.glb --output outputs/example_recon.glb
    python example_recon.py --input in.obj --output out.ply --resolution 1024 --decimation_target 0 --no-remesh

The output is in the coordinates of the input mesh. --raw also saves the mesh before post-processing.
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import time
import argparse
import numpy as np
import torch
import trimesh

import o_voxel
import cumesh
import sdforcer.models as models
import sdforcer.modules.sparse as sp
from sdforcer.pipelines.pixal3d_sdforcer.mesh import AABB, extract_mesh, clean_mesh

ROOT = os.path.dirname(os.path.abspath(__file__))
CORNER_OFFSETS = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                               [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=torch.int64)
TRUNCATION_VOXELS = 4.0     # corner distances are normalized by 4 voxels, as in data_toolkit/dual_sdf.py


def load_mesh(path: str):
    """Vertices / faces of a mesh file (scenes are merged) and the transform into the [-0.5, 0.5]^3 cube."""
    mesh = trimesh.load(path, force='mesh', process=False)
    vertices = torch.from_numpy(np.asarray(mesh.vertices)).float()
    faces = torch.from_numpy(np.asarray(mesh.faces)).long()
    vmin, vmax = vertices.min(0)[0], vertices.max(0)[0]
    center, scale = (vmin + vmax) / 2, 0.99999 / (vmax - vmin).max()
    return (vertices - center) * scale, faces, center, scale


@torch.no_grad()
def encoder_input(vertices: torch.Tensor, faces: torch.Tensor, resolution: int):
    """
    Encoder inputs of a normalized mesh, as written by data_toolkit/dual_grid.py and dual_sdf.py: per active voxel
    the dual vertex (quantized to 8 bits), the intersection flags of the three owned edges and the distance to the
    surface at the 8 corners, truncated at 4 voxels (the encoder uses its absolute value).
    """
    coords, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=vertices, faces=faces, grid_size=resolution, aabb=AABB,
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False)
    dual_vertices = (torch.clamp(dual_vertices * resolution - coords, 0, 1) * 255).round() / 255
    coords = coords.long()

    bvh = cumesh.cuBVH(vertices.cuda(), faces.int().cuda())
    corners = (coords.cuda()[:, None, :] + CORNER_OFFSETS.cuda()[None]).reshape(-1, 3)
    r = resolution + 1
    keys, inverse = torch.unique((corners[:, 0] * r + corners[:, 1]) * r + corners[:, 2], return_inverse=True)
    unique = torch.stack([keys // (r * r), keys // r % r, keys % r], dim=1)
    udf, _, _ = bvh.unsigned_distance((unique.float() / resolution - 0.5).contiguous(), return_uvw=False)
    corner_udf = torch.clamp(udf[inverse].reshape(-1, 8).cpu() * resolution / TRUNCATION_VOXELS, 0, 1)

    batch_coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1).int()
    v = sp.SparseTensor(dual_vertices.float(), batch_coords)
    return v.cuda(), v.replace(intersected.bool()).cuda(), v.replace(corner_udf.float()).cuda()


def main():
    parser = argparse.ArgumentParser(description='SDForcer shape VAE reconstruction')
    parser.add_argument('--input', type=str, required=True, help='mesh file (glb / obj / ply / ...)')
    parser.add_argument('--output', type=str, default='recon.glb')
    parser.add_argument('--model', type=str, default=os.path.join(ROOT, 'checkpoints', 'SDForcer'),
                        help='model folder with ckpts/shape_{enc,dec}_sdforcer_f16c32_fp16')
    parser.add_argument('--resolution', type=int, default=1024, help='O-Voxel resolution (multiple of 16)')
    # post-processing
    parser.add_argument('--remesh', action=argparse.BooleanOptionalAction, default=True,
                        help='narrow-band remeshing + Taubin smoothing')
    parser.add_argument('--remesh_project', type=float, default=0.85,
                        help='fraction of the remeshed vertex displacement projected back to the decoded surface')
    parser.add_argument('--smooth_iters', type=int, default=2, help='Taubin smoothing iterations after remeshing')
    parser.add_argument('--decimation_target', type=int, default=1000000, help='face count of the simplification (0: none)')
    parser.add_argument('--raw', action='store_true', help='also save the mesh before post-processing (<output>_raw)')
    args = parser.parse_args()
    assert args.resolution % 16 == 0, 'the resolution must be a multiple of 16'

    t0 = time.time()
    encoder = models.from_pretrained(os.path.join(args.model, 'ckpts', 'shape_enc_sdforcer_f16c32_fp16')).cuda().eval()
    decoder = models.from_pretrained(os.path.join(args.model, 'ckpts', 'shape_dec_sdforcer_f16c32_fp16')).cuda().eval()
    decoder.set_resolution(args.resolution)

    vertices, faces, center, scale = load_mesh(args.input)
    with torch.no_grad():
        v, intersected, corner_udf = encoder_input(vertices, faces, args.resolution)
        z = encoder(v, intersected, corner_udf)
        print(f'[Encode] {v.feats.shape[0]} voxels at {args.resolution} -> {z.feats.shape[0]} latent tokens')
        dual_vertices, logits, split_weight, _ = decoder.predict_dual_grid(z)
        rec_v, rec_f, stats = extract_mesh(dual_vertices.coords[:, 1:], dual_vertices.feats, logits.feats,
                                           split_weight.feats, args.resolution)
    print(f'[Decode] {len(rec_v)} vertices, {len(rec_f)} faces; {stats}')

    def save(v_, f_, path):
        out = trimesh.Trimesh((v_.cpu().double() / scale.double() + center.double()).numpy(), f_.cpu().numpy(), process=False)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        out.export(path)
        return out

    stem, ext = os.path.splitext(args.output)
    if args.raw:
        save(rec_v, rec_f, f'{stem}_raw{ext}')
    cm, _, _, _ = clean_mesh(rec_v, rec_f, args.resolution, decimation_target=args.decimation_target or None,
                             remesh=args.remesh, remesh_project=args.remesh_project, smooth_iters=args.smooth_iters,
                             verbose=True)
    cm.unify_face_orientations()
    out_v, out_f = cm.read()
    save(out_v, out_f, args.output)
    print(f'[Done] {args.output}: {len(out_v)} vertices, {len(out_f)} faces, {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
