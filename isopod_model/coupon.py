"""
coupon.py (27 Nov 2026) -- a test strip of a built animal: its head joint and its first body joint, as built.

Whether a joint prints loose depends on the printer, the filament and the settings as much as on the geometry (Claire's
prints, 26 Nov: 0.35 x the isopod's kit came off the bed fused, 0.50 moves). The coupon is the middle strip of the
finished print -- the rear of the head, the first segment and the second, cut to the joint kit's width -- so it carries
the same balls, sockets, plate lips and gaps as the whole animal and prints in a fraction of the time. If the coupon's
two joints move, the animal's will.

coupon(pieces, pivots, kit) -> the three cropped pieces (print mm, on the bed as built).
"""
import numpy as np, trimesh
import manifold3d as mf

HALF_W = 1.3        # the strip's half-width, x the kit's own half-width (rows.KIT_HALF_W), so the fork and column are whole
MIN_HALF_W = 10.0   # print mm: never narrower than this (it has to stand on the bed)
HEAD_LEN = 1.6      # how much of the head ahead of its joint is kept, x the kit's pitch (18 mm x kit)


def _man(t):
    t = trimesh.Trimesh(np.asarray(t.vertices), np.asarray(t.faces), process=False); t.merge_vertices()
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def _tri(m):
    me = m.to_mesh(); return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts), process=False)


def coupon(pieces, pivots, kit, kit_half_w=15.0, pitch=18.0):
    """pieces: the build's pieces in print mm, head first (at least three); pivots: per-joint (y, z) in print mm;
    kit: the joint kit, x the isopod's. Returns [head rear, seg0, seg1] cut to the strip; each one closed solid."""
    if len(pieces) < 3 or len(pivots) < 2: raise ValueError("a coupon needs a head and two more pieces")
    w = max(MIN_HALF_W, HALF_W * kit_half_w * kit); y0 = float(pivots[0][0]) - HEAD_LEN * pitch * kit
    lo = np.min([p.bounds[0] for p in pieces[:3]], axis=0) - 1.0; hi = np.max([p.bounds[1] for p in pieces[:3]], axis=0) + 1.0
    cx = float(np.mean([pieces[1].bounds[0][0], pieces[1].bounds[1][0]]))       # the midline: the first segment is symmetric about it
    out = []
    for k, p in enumerate(pieces[:3]):
        a = np.array([cx - w, max(lo[1], y0) if k == 0 else lo[1], lo[2]]); b = np.array([cx + w, hi[1], hi[2]])
        m = _man(p) ^ mf.Manifold.cube((b - a).tolist()).translate(a.tolist())
        parts = sorted(m.decompose(), key=lambda c: -c.volume())
        if not parts or parts[0].volume() <= 0: raise ValueError("the strip missed a piece")
        out.append(_tri(parts[0]))
    return out
