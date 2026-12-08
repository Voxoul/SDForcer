"""
Mesh extraction and GLB export of the Pixal3D-SDForcer pipeline.

Extraction (`extract_mesh`), from the decoder's dual vertices, intersection logits and split weights:
  1. intersection parity repair: greedy flips of the predicted edge-intersection flags (add or remove, cost = |logit|)
     so that every voxel face is covered by an even number of quads; vertices are not moved;
  2. O-Voxel mesh extraction (`flexible_dual_grid_to_mesh`);
  3. small-loop filling: simple boundary loops of <= 16 edges are closed with a minimum-area triangulation of the
     loop vertices (no new vertices).

Export (`to_glb`): narrow-band remeshing of the extracted mesh with partial projection back to it,
light Taubin smoothing, cleanup (duplicate faces, non-manifold edges after simplification, floating and distant
small components), simplification, UV unwrapping and texture baking as in `o_voxel.postprocess.to_glb`.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# primal edge ring (4 voxels sharing an edge), o_voxel flexible_dual_grid_to_mesh edge_neighbor_voxel_offset
RING_OFF = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
]
AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]


# ----------------------------------------------------------------------------- intersection parity repair
def _make_key(c, R):
    c = c.long()
    return (c[..., 0] * R + c[..., 1]) * R + c[..., 2]


def _pair_key(a, b, K):
    return torch.minimum(a, b) * K + torch.maximum(a, b)


def _lookup(keys, q):
    srt, order = keys.sort()
    flat = q.reshape(-1)
    idx = torch.searchsorted(srt, flat).clamp_max(srt.numel() - 1)
    return torch.where(srt[idx] == flat, order[idx], torch.full_like(idx, -1)).reshape(q.shape)


@torch.no_grad()
def repair_intersection_parity(coords, flag_logit, iters=4096, lam=0.5, max_cost=4.0):
    """
    Greedy parity repair of the edge-intersection flags. Each iteration flips the flags that reduce the number of
    voxel faces covered by an odd number of quads the most (score = gain - lam * |logit|, flips with
    |logit| >= max_cost are not allowed), until no face improves.

    Args:
        coords: [N, 3] int voxel coords.
        flag_logit: [N, 3] intersection logits of the three owned edges.

    Returns:
        (flags [N, 3] bool, stats)
    """
    dev = coords.device
    R = int(coords.max()) + 3
    K = R ** 3
    keys = _make_key(coords, R)
    ring_keys = _make_key(coords[:, None, None, :].long() + torch.tensor(RING_OFF, device=dev)[None], R)
    ring_exist = _lookup(keys, ring_keys) >= 0
    flags = flag_logit > 0
    z = flag_logit

    cand = ring_exist.all(-1)
    cidx = cand.reshape(-1).nonzero(as_tuple=True)[0]
    rk = ring_keys.reshape(-1, 4)[cidx]
    zc = z.reshape(-1)[cidx]
    f = flags.reshape(-1)[cidx].clone()
    pairs = torch.stack([_pair_key(rk[:, k], rk[:, (k + 1) % 4], K) for k in range(4)], 1)
    del rk, ring_keys
    up, pid = torch.unique(pairs.reshape(-1), return_inverse=True)
    pid = pid.reshape(-1, 4)
    U = up.numel()
    del up, pairs
    cnt = torch.bincount(pid[f].reshape(-1), minlength=U)
    tie = torch.arange(f.numel(), device=dev).float() * 1e-9
    added = removed = it = 0
    odd_hist = []
    for it in range(1, iters + 1):
        odd_face = (cnt % 2) == 1
        n_odd = int(odd_face.sum())
        odd_hist.append(n_odd)
        if len(odd_hist) > 8 and odd_hist[-8] - n_odd <= 0:
            break
        e_ids = odd_face[pid].any(1).nonzero(as_tuple=True)[0]
        odd = odd_face[pid[e_ids]]
        gain = 2 * odd.sum(1) - 4
        fe = f[e_ids]
        cost = torch.where(fe, zc[e_ids], -zc[e_ids])
        allowed = (gain >= 2) & (cost < max_cost)
        if not allowed.any():
            break
        e_ids, odd, gain, cost = e_ids[allowed], odd[allowed], gain[allowed], cost[allowed]
        score = gain.float() - lam * cost + tie[e_ids]
        face = pid[e_ids][odd]
        rep = torch.arange(e_ids.numel(), device=dev)[:, None].expand(-1, 4)[odd]
        best = torch.full((U,), -1e9, device=dev).scatter_reduce(0, face, score[rep], 'amax')
        votes = torch.zeros(e_ids.numel(), dtype=torch.long, device=dev).index_add_(
            0, rep, (score[rep] >= best[face]).long())
        flip_ids = e_ids[votes >= 2]
        if flip_ids.numel() == 0:
            break
        was = f[flip_ids]
        added += int((~was).sum())
        removed += int(was.sum())
        delta = torch.where(was, -1, 1)[:, None].expand(-1, 4).reshape(-1)
        cnt.index_add_(0, pid[flip_ids].reshape(-1), delta)
        f[flip_ids] = ~was
    out = flags.clone().reshape(-1)
    out[cidx] = f
    return out.reshape(flags.shape), dict(added=added, removed=removed, iters=it,
                                          odd_faces_start=odd_hist[0] if odd_hist else 0,
                                          odd_faces_end=int(((cnt % 2) == 1).sum()))


# ----------------------------------------------------------------------------- small-loop filling
def _boundary(faces):
    E = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    s = np.sort(E, 1).astype(np.int64)
    # 1-D key a * n + b (b < n): same order / first indices / counts as np.unique(axis=0), much faster
    _, idx, cnt = np.unique(s[:, 0] * (int(s.max()) + 1) + s[:, 1], return_index=True, return_counts=True)
    return E[idx[cnt == 1]], int((cnt > 2).sum())


def _min_area_triangulation(P):
    L = len(P)
    if L == 3:
        return [(0, 1, 2)]

    def area(i, k, j):
        return 0.5 * np.linalg.norm(np.cross(P[k] - P[i], P[j] - P[i]))
    W = np.zeros((L, L))
    Kt = -np.ones((L, L), int)
    for gap in range(2, L):
        for i in range(0, L - gap):
            j = i + gap
            best, bk = np.inf, -1
            for k in range(i + 1, j):
                c = W[i, k] + W[k, j] + area(i, k, j)
                if c < best:
                    best, bk = c, k
            W[i, j], Kt[i, j] = best, bk
    tris, stack = [], [(0, L - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = Kt[i, j]
        tris.append((i, k, j))
        stack += [(i, k), (k, j)]
    return tris


def fill_small_loops(V, F, max_edges=16):
    """
    Fill simple closed boundary loops (every loop vertex has exactly 2 boundary edges) of 3..max_edges edges with a
    minimum-area triangulation; new faces are wound against the adjacent boundary faces.
    V [n, 3] float, F [m, 3] int (numpy). Returns (F2, stats); V is unchanged.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    F = np.asarray(F, np.int64)
    b_dir, nm_before = _boundary(F)
    n = len(V)
    und = np.sort(b_dir, 1)
    g = sp.coo_matrix((np.ones(len(und)), (und[:, 0], und[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    deg = np.bincount(und.ravel(), minlength=n)
    comp_e = lab[und[:, 0]]
    ecount = np.bincount(comp_e)
    vs = np.unique(und.ravel())
    vcount = np.bincount(lab[vs], minlength=len(ecount))
    bad = np.zeros(len(ecount), bool)
    np.logical_or.at(bad, lab[vs], deg[vs] != 2)
    ok = (~bad) & (ecount == vcount) & (ecount >= 3) & (ecount <= max_edges)
    nb = -np.ones((n, 2), np.int64)
    pos = np.zeros(n, int)
    for a, b in und[ok[comp_e]]:
        nb[a, pos[a]] = b; pos[a] += 1
        nb[b, pos[b]] = a; pos[b] += 1
    directed = set(map(tuple, b_dir[ok[comp_e]].tolist()))
    start = {}
    for v in vs:
        c = lab[v]
        if ok[c] and c not in start:
            start[c] = v
    new_faces, hist = [], {}
    for c, v0 in start.items():
        loop = [v0]
        prev, cur = -1, v0
        while True:
            a, b = nb[cur]
            nxt = a if a != prev else b
            if nxt == v0:
                break
            loop.append(nxt)
            prev, cur = cur, nxt
            if len(loop) > max_edges:
                break
        if len(loop) != ecount[c]:
            continue
        fwd = sum((loop[i], loop[(i + 1) % len(loop)]) in directed for i in range(len(loop)))
        reverse = fwd * 2 >= len(loop)
        for i, k, j in _min_area_triangulation(V[loop]):
            t = (loop[i], loop[k], loop[j])
            new_faces.append((t[0], t[2], t[1]) if reverse else t)
        hist[len(loop)] = hist.get(len(loop), 0) + 1
    F2 = np.concatenate([F, np.asarray(new_faces, np.int64).reshape(-1, 3)], 0)
    b_after, nm_after = _boundary(F2)
    return F2, dict(boundary_before=int(len(b_dir)), boundary_after=int(len(b_after)),
                    nonmanifold_before=nm_before, nonmanifold_after=nm_after,
                    loops_filled=int(sum(hist.values())), faces_added=len(new_faces))


# ----------------------------------------------------------------------------- extraction
@torch.no_grad()
def extract_mesh(coords: torch.Tensor, vertices: torch.Tensor, flag_logit: torch.Tensor, split_weight: torch.Tensor,
                 grid_size: int, max_loop_edges: int = 16) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """
    Mesh of one decoded dual grid with intersection parity repair and small-loop filling.

    Args:
        coords: [N, 3] int voxel coords; vertices: [N, 3] dual vertices; flag_logit: [N, 3] intersection logits;
        split_weight: [N, 1] quad split weights (the outputs of `SDForcerShapeDecoder.predict_dual_grid`).

    Returns:
        (vertices [n, 3] float cuda, faces [m, 3] int cuda, stats)
    """
    from o_voxel.convert import flexible_dual_grid_to_mesh
    stats = {}
    flags, stats['parity_repair'] = repair_intersection_parity(coords, flag_logit.float())
    v, f = flexible_dual_grid_to_mesh(coords, vertices, flags, split_weight, aabb=AABB, grid_size=grid_size, train=False)
    f2, stats['loop_fill'] = fill_small_loops(v.cpu().numpy().astype(np.float64), f.cpu().numpy(), max_loop_edges)
    return v, torch.from_numpy(f2).to(v.device).int(), stats


# ----------------------------------------------------------------------------- GLB export
def remove_floating_components(vertices: torch.Tensor, faces: torch.Tensor, grid_size: int, max_area: float = 1e-4,
                               gap_voxels: float = 6.0):
    """
    Drop small floating pieces. Connected components (by shared vertex position) are grouped when they come within
    gap_voxels / grid_size of each other; a group is dropped when it contains no component of area >= max_area and its
    total area is < max_area (so a floater broken into several nearby pieces goes as a whole). Small parts touching a
    larger part (layered ornaments, split non-manifold vertices) are kept. Returns (faces, number of removed components).
    """
    import scipy.sparse as ssp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    V, F = vertices.detach().cpu().numpy().astype(np.float64), faces.detach().cpu().numpy().astype(np.int64)
    # weld coincident vertices first: repair_non_manifold_edges splits vertices, which would cut one floating piece into
    # several index-components lying on each other and keep all of them
    V, weld = np.unique(V, axis=0, return_inverse=True)
    F = weld.reshape(-1)[F]
    n = len(V)
    rows, cols = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    _, vlab = connected_components(ssp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    flab = vlab[F[:, 0]]
    fa = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    area = np.bincount(flab, weights=fa, minlength=vlab.max() + 1)
    used = np.zeros(n, bool); used[F.reshape(-1)] = True
    small = np.where((area > 0) & (area < max_area))[0]
    tree = cKDTree(V[used]); ulab = vlab[used]
    parent = {}                                          # union-find over components near a small component
    def find(a):
        while parent.get(a, a) != a:
            parent[a] = parent.get(parent[a], parent[a]); a = parent[a]
        return a
    for c in small:
        near = tree.query_ball_point(V[vlab == c], r=gap_voxels / grid_size)
        for o in np.unique(ulab[np.concatenate([np.asarray(x, dtype=np.int64) for x in near])]):
            ra, rb = find(c), find(int(o))
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for c in small:
        groups.setdefault(find(c), []).append(c)
    big = set(np.where(area >= max_area)[0].tolist())
    drop = []
    for root, members in groups.items():
        # members only lists small components; a group reaching a large component has that component as a member
        linked = [o for o in parent if find(o) == root]
        if root in big or any(o in big for o in linked):
            continue
        if area[members].sum() < max_area:
            drop.extend(members)
    if not drop:
        return faces, 0
    keep = ~np.isin(flab, drop)
    return faces[torch.from_numpy(keep).to(faces.device)], len(drop)


def remove_far_components(vertices: torch.Tensor, faces: torch.Tensor, grid_size: int, max_area: float = 1e-3,
                          min_gap_voxels: float = 15.0):
    """
    Drop pieces far from the main body: every connected component (by shared vertex position) other than the largest
    one, with area < max_area and whose nearest vertex is more than min_gap_voxels / grid_size from the largest
    component (e.g. a surface mark generated as a sheet floating in front of the body).
    Returns (faces, number of removed components).
    """
    import scipy.sparse as ssp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    V, F = vertices.detach().cpu().numpy().astype(np.float64), faces.detach().cpu().numpy().astype(np.int64)
    V, weld = np.unique(V, axis=0, return_inverse=True)
    F = weld.reshape(-1)[F]
    n = len(V)
    rows, cols = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    nc, vlab = connected_components(ssp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    flab = vlab[F[:, 0]]
    fa = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    area = np.bincount(flab, weights=fa, minlength=nc)
    main = int(np.argmax(area))
    used = np.zeros(n, bool); used[F.reshape(-1)] = True
    cand = used & (vlab != main) & (area[vlab] < max_area)
    if not cand.any():
        return faces, 0
    dist = cKDTree(V[used & (vlab == main)]).query(V[cand])[0]
    gap = np.full(nc, np.inf); np.minimum.at(gap, vlab[cand], dist)
    drop = np.where(np.isfinite(gap) & (gap * grid_size > min_gap_voxels))[0]      # gap stays inf for non-candidates
    if len(drop) == 0:
        return faces, 0
    keep = ~np.isin(flab, drop)
    return faces[torch.from_numpy(keep).to(faces.device)], len(drop)


def fix_zero_area_uvs(faces: torch.Tensor, uvs: torch.Tensor, vmaps: torch.Tensor, texture_size: int, min_texels: float = 0.01):
    """
    UV unwrapping collapses some small faces (3D area ~0.2 voxel^2) to zero UV area; the bake covers no texel for them, so
    their colour is whatever the gutter fill pushes in from neighbouring charts (dark dots). Each such face (UV area < min_texels texels) gets the UV centroid of an adjacent face with
    a normal UV area (adjacent = sharing a 3D vertex, vmaps), so it shows that neighbour's colour. Only UV vertices used
    exclusively by such faces are moved. Returns (uvs, number of faces fixed).
    """
    f = faces.long()
    U = uvs[f] * texture_size
    area = 0.5 * ((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 2, 0] - U[:, 0, 0]) * (U[:, 1, 1] - U[:, 0, 1])).abs()
    bad = area < min_texels
    if not bad.any():
        return uvs, 0
    good = ~bad
    of = vmaps.long()[f]                                      # 3D vertex ids (UV seams welded)
    owner = torch.full((int(vmaps.max()) + 1,), -1, dtype=torch.long, device=uvs.device)
    gi = torch.nonzero(good).squeeze(1)
    for k in range(3):
        owner[of[gi, k]] = gi                                 # some good face touching each 3D vertex
    bi = torch.nonzero(bad).squeeze(1)
    nb = torch.stack([owner[of[bi, k]] for k in range(3)], 1).max(1).values
    ok = nb >= 0
    bi, nb = bi[ok], nb[ok]
    cen = uvs[f[nb]].mean(1)
    used_by_good = torch.zeros(len(uvs), dtype=torch.bool, device=uvs.device)
    used_by_good[f[good].reshape(-1)] = True
    uvs = uvs.clone()
    for k in range(3):
        vid = f[bi, k]
        m = ~used_by_good[vid]
        uvs[vid[m]] = cen[m]
    return uvs, int(len(bi))


def fill_unmapped(images: List[np.ndarray], mask: np.ndarray) -> List[np.ndarray]:
    """
    Texels outside `mask` (gutters between UV charts, samples outside the voxels) take the value of the nearest mapped
    texel, for all maps at once (one distance transform; ~1 s at 4096^2 vs ~26 s for cv2.inpaint TELEA on the four maps,
    with the same mapped texels and visually identical renders).
    """
    import cv2
    if mask.all() or not mask.any():
        return images
    _, label = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    src = np.flatnonzero(mask.ravel())[label.ravel() - 1]     # labels number the mapped texels in raster order
    return [im.reshape(src.size, -1)[src].reshape(im.shape) for im in images]


def taubin_smooth(vertices: torch.Tensor, faces: torch.Tensor, iters: int, max_disp: float, lam=0.5, mu=-0.53):
    """
    Taubin smoothing (lambda / mu steps, no shrinkage) of the remeshed surface against the sub-voxel saw-tooth along
    creases. Uniform neighbour average over unique edges; the total displacement of every vertex is clamped
    to max_disp (world units) so sharp features move at most that much.
    """
    f = faces.long()
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).sort(1).values.unique(dim=0)
    e = torch.cat([e, e.flip(1)])
    deg = torch.zeros(len(vertices), device=vertices.device).index_add_(0, e[:, 0], torch.ones(len(e), device=vertices.device))
    v0 = vertices.clone(); v = vertices.clone()
    for _ in range(iters):
        for w in (lam, mu):
            avg = torch.zeros_like(v).index_add_(0, e[:, 0], v[e[:, 1]]) / deg.clamp_min(1)[:, None]
            v = v + w * (avg - v) * (deg > 0)[:, None]
    d = v - v0; n = d.norm(dim=1, keepdim=True)
    return v0 + d * (max_disp / n.clamp_min(1e-12)).clamp(max=1.0)


def clean_mesh(vertices: torch.Tensor, faces: torch.Tensor, grid_size: int, decimation_target: Optional[int] = 1000000,
               remesh: bool = True, remesh_project: float = 0.85,
               smooth_iters: int = 2, smooth_max_disp: float = 0.25, far_component: Optional[dict] = None,
               verbose: bool = False):
    """
    Geometry part of the export: narrow-band remeshing with partial projection back to the input surface, Taubin smoothing, cleanup (duplicate faces, non-manifold edges after simplification, floating and
    distant small components) and simplification. Arguments as in `to_glb`; vertices in the [-0.5, 0.5]^3 cube.

    Returns:
        (cm, bvh, ref_vertices, ref_faces): the cleaned cumesh.CuMesh, and the BVH of the mesh the cleaned surface
        refers to (the input) with its vertices and faces.
    """
    import cumesh

    vertices, faces = vertices.float().cuda().contiguous(), faces.int().cuda().contiguous()
    aabb = torch.tensor(AABB, dtype=torch.float32, device='cuda')
    voxel_size = (aabb[1] - aabb[0]) / grid_size

    cm = cumesh.CuMesh()
    cm.init(vertices, faces)
    if remesh:
        bvh = cumesh.cuBVH(vertices, faces)
        center, scale = aabb.mean(dim=0), (aabb[1] - aabb[0]).max().item()
        cm.init(*cumesh.remeshing.remesh_narrow_band_dc(vertices, faces, center=center,
                                                        scale=(grid_size + 3 * 1) / grid_size * scale,
                                                        resolution=grid_size, band=1, project_back=remesh_project,
                                                        verbose=verbose, bvh=bvh))
        cm.remove_small_connected_components(1e-5)
        if verbose:
            print(f'[to_glb] remesh (project {remesh_project}): {cm.num_vertices} vertices, {cm.num_faces} faces')
        if smooth_iters:
            v_, f_ = cm.read()
            cm.init(taubin_smooth(v_, f_, int(smooth_iters), smooth_max_disp * voxel_size[0].item()).contiguous(), f_)
    else:
        bvh = cumesh.cuBVH(vertices, faces)                  # attributes are sampled on the extracted mesh
    cm.remove_duplicate_faces()
    # non-manifold edges are split only after the simplification: simplifying the two sides of a split edge
    # independently tears them apart
    if decimation_target is not None and cm.num_faces > decimation_target:
        cm.simplify(decimation_target, verbose=verbose)
        cm.remove_duplicate_faces()
    cm.repair_non_manifold_edges()
    cm.unify_face_orientations()
    if remesh:
        v_, f_ = cm.read()
        f_kept, n_drop = remove_floating_components(v_, f_, grid_size)
        if n_drop:
            cm.init(v_, f_kept.contiguous())
            cm.remove_unreferenced_vertices()
        if verbose:
            print(f'[to_glb] removed {n_drop} floating components ({len(f_) - len(f_kept)} faces)')
        if far_component:
            v_, f_ = cm.read()
            f_kept, n_far = remove_far_components(v_, f_, grid_size, **far_component)
            if n_far:
                cm.init(v_, f_kept.contiguous())
                cm.remove_unreferenced_vertices()
            if verbose:
                print(f'[to_glb] removed {n_far} components far from the body ({len(f_) - len(f_kept)} faces)')
    if verbose:
        print(f'[to_glb] cleaned: {cm.num_vertices} vertices, {cm.num_faces} faces')

    return cm, bvh, vertices, faces


def to_glb(mesh, attr_layout, grid_size: int, decimation_target: Optional[int] = 1000000, texture_size: int = 4096,
           remesh: bool = True, remesh_project: float = 0.85,
           smooth_iters: int = 2, smooth_max_disp: float = 0.25, far_component: Optional[dict] = None,
           verbose: bool = False):
    """
    GLB export of an extracted mesh (see the module docstring).

    Args:
        mesh: MeshWithVoxel (vertices, faces, attrs, coords).
        attr_layout: slices of base_color / metallic / roughness / alpha in mesh.attrs.
        grid_size: resolution of the attribute voxels.
        decimation_target: face count of the simplification (None: no simplification).
        remesh: remesh (narrow band 1, vertices projected back by `remesh_project`); otherwise the extracted mesh
            is only cleaned.
        smooth_iters, smooth_max_disp: Taubin smoothing after remeshing (displacement <= smooth_max_disp voxels).
        far_component: {'max_area', 'min_gap_voxels'} of remove_far_components (None: off).

    Returns:
        trimesh.Trimesh in GLB axes.
    """
    import cumesh
    import nvdiffrast.torch as dr
    import trimesh
    import trimesh.visual
    from PIL import Image
    from flex_gemm.ops.grid_sample import grid_sample_3d

    vertices, faces = mesh.vertices.float().cuda().contiguous(), mesh.faces.int().cuda().contiguous()
    attr_volume, coords = mesh.attrs, mesh.coords
    aabb = torch.tensor(AABB, dtype=torch.float32, device='cuda')
    gs = torch.tensor([grid_size] * 3, dtype=torch.int32, device='cuda')
    voxel_size = (aabb[1] - aabb[0]) / gs

    cm, bvh, vertices, faces = clean_mesh(
        vertices, faces, grid_size, decimation_target=decimation_target, remesh=remesh, remesh_project=remesh_project,
        smooth_iters=smooth_iters, smooth_max_disp=smooth_max_disp,
        far_component=far_component, verbose=verbose)

    # UV parameterization, texture baking and material as in o_voxel.postprocess.to_glb
    out_vertices, out_faces, out_uvs, out_vmaps = cm.uv_unwrap(
        compute_charts_kwargs={"threshold_cone_half_angle_rad": np.radians(90.0), "refine_iterations": 0,
                               "global_iterations": 1, "smooth_strength": 1},
        xatlas_pack_charts_kwargs={"resolution": texture_size},   # pack at the baked resolution (0: ~1024, 42 % vs 63 % texels used)
        return_vmaps=True, verbose=verbose)
    out_vertices, out_faces, out_uvs, out_vmaps = out_vertices.cuda(), out_faces.cuda(), out_uvs.cuda(), out_vmaps.cuda()
    cm.compute_vertex_normals()
    out_normals = cm.read_vertex_normals()[out_vmaps]

    ctx = dr.RasterizeCudaContext()
    uvs_rast = torch.cat([out_uvs * 2 - 1, torch.zeros_like(out_uvs[:, :1]), torch.ones_like(out_uvs[:, :1])], dim=-1).unsqueeze(0)
    rast = torch.zeros((1, texture_size, texture_size, 4), device='cuda', dtype=torch.float32)
    for i in range(0, out_faces.shape[0], 100000):
        rast_chunk, _ = dr.rasterize(ctx, uvs_rast, out_faces[i:i + 100000], resolution=[texture_size, texture_size])
        mask_chunk = rast_chunk[..., 3:4] > 0
        rast_chunk[..., 3:4] += i
        rast = torch.where(mask_chunk, rast_chunk, rast)
    mask = rast[0, ..., 3] > 0
    pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]
    valid_pos = pos[mask]
    _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)
    orig_tri_verts = vertices[faces[face_id.long()]]
    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)
    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device='cuda')
    attrs[mask] = grid_sample_3d(
        attr_volume, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
        shape=torch.Size([1, attr_volume.shape[1], *gs.tolist()]),
        grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3), mode='trilinear')
    # samples outside every active voxel are 0 (black dots, e.g. on remeshed patches over holes): treat those texels as
    # unmapped so that they take the colour of the nearest mapped texel (fill_unmapped)
    occ = grid_sample_3d(
        torch.ones_like(attr_volume[:, :1]), torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
        shape=torch.Size([1, 1, *gs.tolist()]),
        grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3), mode='trilinear').reshape(-1)
    empty = torch.zeros_like(mask); empty[mask] = occ < 1e-3
    mask = mask & ~empty
    if verbose:
        print(f'[to_glb] bake: {int(empty.sum())} texels outside the voxels -> filled')

    mask = mask.cpu().numpy()
    base_color = np.clip(attrs[..., attr_layout['base_color']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs[..., attr_layout['metallic']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    roughness = np.clip(attrs[..., attr_layout['roughness']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    alpha = np.clip(attrs[..., attr_layout['alpha']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    base_color, metallic, roughness, alpha = fill_unmapped([base_color, metallic, roughness, alpha], mask)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)),
        metallicFactor=1.0, roughnessFactor=1.0, alphaMode='OPAQUE',
        doubleSided=True,                                    # open boundaries may remain
    )
    # zero-area UVs (small faces collapsed by the unwrap) take an adjacent face's UV. Done after the bake: moving UVs
    # before it turns partly-shared faces into slivers across the atlas that overwrite other charts when rasterized.
    out_uvs, n_uvfix = fix_zero_area_uvs(out_faces, out_uvs, out_vmaps, texture_size)
    if verbose:
        print(f'[to_glb] zero-area UV faces reassigned to a neighbour: {n_uvfix}')
    vertices_np, faces_np = out_vertices.cpu().numpy(), out_faces.cpu().numpy()
    uvs_np, normals_np = out_uvs.cpu().numpy(), out_normals.cpu().numpy()
    vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]
    normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2], -normals_np[:, 1]
    uvs_np[:, 1] = 1 - uvs_np[:, 1]
    return trimesh.Trimesh(vertices=vertices_np, faces=faces_np, vertex_normals=normals_np, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material))
