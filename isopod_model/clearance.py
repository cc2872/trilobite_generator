"""
clearance.py (27 Nov 2026) -- the last step of a print build: no two pieces closer than the joint's own gap.

The joint kit's ball sits in its socket with ISO_CLEAR x kit of clearance, and that is the tightest gap a build is meant
to have. Some builds came out tighter elsewhere: the head resting on the first segment along a strip at the bed (a gap
of 0 on the harpetid: the head printed welded, and came off when the joints were forced), a pleural tip a few hundredths
of a mm under the head's side arm. check.contacts measures OVERLAP VOLUME, so pieces that touch without overlapping
passed as "contacts: none".

open_tight(pieces, names, gap) measures the distance between every pair of pieces whose boxes meet and, where it is
below `gap`, cuts one of them back to it:
    head / first segment   the head gives (its socket side);
    head / another piece   that piece gives (the body under a spine or side arm; Claire's rule, 12 Nov 2026);
    two body pieces        the rear one gives.
The cut is the keeper's nearby surface swept by a ball of radius `gap` (each triangle near the giver: the hull of a ball
at its corners), so the ball and socket, already `gap` apart, are not touched. Pieces in print mm.

catches(pieces, pivots, kit) is the other half of "will the head stay on": at every joint the rear piece is slid away
from the front one (straight back, back and up, back and down, up, down, sideways) until the two solids collide, and the
volume they would then have to share to go 0.5-1 mm further is the catch -- the lip that holds the ball. The harpetid's
head came off in Claire's hands (26 Nov); a head joint held by much less lip than the body joints is reported.
"""
import numpy as np, trimesh
import manifold3d as mf
from scipy.spatial import cKDTree

TOL = 0.01          # mm: a pair is tight when its gap is below `gap` by more than this
REACH = 0.35        # mm beyond `gap`: the keeper's triangles this near the giver are swept
MAX_CUT = 0.02      # a cut that would remove more than this share of a piece is refused (reported, the piece left alone)
MARGIN = 0.15       # mm added to the reach when the giver distance is read from a KD-tree of its surface (which over-
#                     estimates the true surface distance by up to half the sample spacing): over-select, never miss
_ICO0 = trimesh.creation.icosphere(subdivisions=0, radius=1.0)      # the swept ball: a 12-vertex icosahedron (few hull
_ICO0_INSC = float(np.abs((_ICO0.triangles.mean(1) * _ICO0.face_normals).sum(1)).min())   # points -> a fast union); its
_BALL = _ICO0.vertices / _ICO0_INSC                                # vertices scaled so the solid CIRCUMSCRIBES the unit
#                     sphere (inscribed radius 1), so a ball of radius gap is contained -> the gap is opened, never under-cut


def _man(t):
    t = trimesh.Trimesh(np.asarray(t.vertices), np.asarray(t.faces), process=False); t.merge_vertices()
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def _tri(m):
    me = m.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts), process=False)


def _box(m):
    b = m.bounding_box(); return np.array(b[:3]), np.array(b[3:])


def _grown(keep, give, gap):
    """The keeper grown by `gap` where it is within gap + REACH of the giver, as one solid (empty when nothing is near).
    1 Dec 2026: the giver is first cropped to the keeper's box and its surface sampled into a KD-tree, so the per-keeper-
    point distance is a fast nearest-neighbour query instead of trimesh.proximity.closest_point over the whole giver
    (that one call was minutes on a 400k-face head); the ball is the coarse _BALL above (far fewer hull points -> a much
    faster union). Same cut to within the ball's faceting, erring looser, never tighter. Pieces in print mm."""
    K = keep.to_mesh(); V = np.asarray(K.vert_properties)[:, :3].astype(float); F = np.asarray(K.tri_verts)
    klo, khi = V.min(0), V.max(0); m = gap + REACH + 1.0
    crop = mf.Manifold.cube((khi - klo + 2 * m).tolist()).translate((klo - m).tolist())
    g = _tri(give ^ crop)                                                  # just the slice of the giver near the keeper
    if not len(g.faces): return None
    samples = np.vstack([g.vertices, g.triangles.mean(1)])                 # its surface as points (vertices + centroids)
    pts = np.vstack([V[F].mean(1), V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]])
    d = cKDTree(samples).query(pts, workers=-1)[0]
    sel = np.where(d.reshape(4, -1).min(0) < gap + REACH + MARGIN)[0]
    if not len(sel): return None
    ball = _BALL * gap
    return mf.Manifold.batch_boolean([mf.Manifold.hull_points(np.vstack([ball + V[v] for v in F[f]]).astype(np.float32)) for f in sel], mf.OpType.Add)


def open_tight(pieces, names, gap):
    """pieces: trimesh meshes in print mm, head first; names alongside. Returns (pieces, report): the list with the cut
    pieces replaced (the others are the same objects), and report = dict(gap, min_gap, pairs=[dict(a, b, was, now, gave,
    removed_mm3)], skipped=[...]). min_gap = the smallest distance between any two pieces afterwards."""
    M = [_man(p) for p in pieces]; ok = [m.status() == mf.Error.NoError and m.volume() > 0 for m in M]
    rep = dict(gap=round(float(gap), 4), pairs=[], skipped=[names[i] for i, o in enumerate(ok) if not o]); out = list(pieces)
    B = [_box(m) if ok[i] else None for i, m in enumerate(M)]
    near = [(i, j) for i in range(len(M)) for j in range(i + 1, len(M)) if ok[i] and ok[j]
            and np.all(B[i][0] - 1 < B[j][1]) and np.all(B[j][0] - 1 < B[i][1])]
    dist = {(i, j): float(M[i].min_gap(M[j], gap + 1.0)) for i, j in near}
    for (i, j), d0 in sorted(dist.items()):
        if d0 >= gap - TOL: continue
        g, k = (i, j) if (i == 0 and j == 1) else (j, i)                      # who gives (see the module's note)
        grown = _grown(M[k], M[g], gap)
        if grown is None: continue
        v0 = M[g].volume(); cut = sorted((M[g] - grown).decompose(), key=lambda c: -c.volume())
        if not cut or v0 - cut[0].volume() > MAX_CUT * v0:
            rep["pairs"].append(dict(a=names[i], b=names[j], was=round(d0, 3), now=round(d0, 3), gave=None, removed_mm3=0.0)); continue
        M[g] = cut[0]; out[g] = _tri(M[g])
        rep["pairs"].append(dict(a=names[i], b=names[j], was=round(d0, 3), gave=names[g], removed_mm3=round(v0 - M[g].volume(), 2)))
    changed = {names.index(p["gave"]) for p in rep["pairs"] if p.get("gave")}
    for (i, j) in near:
        if i in changed or j in changed: dist[(i, j)] = float(M[i].min_gap(M[j], gap + 1.0))
    for p in rep["pairs"]:
        if p.get("gave"): p["now"] = round(dist[(names.index(p["a"]), names.index(p["b"]))], 3)
    rep["min_gap"] = round(min(dist.values()), 3) if dist else None
    return out, rep


PULL = dict(back=(0, 1, 0), back_up=(0, 0.7071, 0.7071), back_down=(0, 0.7071, -0.7071), up=(0, 0, 1), down=(0, 0, -1), side=(1, 0, 0))
TRAVEL_MAX, TRAVEL_STEP = 3.0, 0.1      # print mm: how far a piece is slid looking for the collision, and in what steps
WEAK = 0.6                              # the head's catch below this share of the body joints' median is reported


def catches(pieces, pivots, kit, kit_half_w=15.0, pitch=18.0):
    """Per joint k (pieces k and k+1; pivots (y, z) print mm): dict(free=mm the rear piece travels straight back before
    it collides, catch=mm3 holding it against a pull (the least over back / back_up / back_down), loose=[directions in
    which it never collides within TRAVEL_MAX]). Both pieces are cropped to the joint (the kit's strip) first."""
    out = []
    for k, (yc, zc) in enumerate(pivots):
        if k + 1 >= len(pieces): break
        w = 1.3 * kit_half_w * kit; d = 1.4 * pitch * kit
        lo = [-w + _mid(pieces[k + 1]), float(yc) - d, -1.0]; box = mf.Manifold.cube([2 * w, 2 * d, 1.5 * pitch * kit + 1.0]).translate(lo)
        a = _man(pieces[k]) ^ box; b = _man(pieces[k + 1]) ^ box
        if a.volume() <= 0 or b.volume() <= 0: out.append(dict(free=None, catch=None, loose=["not measured"])); continue
        res = {}
        for name, v in PULL.items():
            v = np.asarray(v, float); free = None
            for t in np.arange(TRAVEL_STEP, TRAVEL_MAX + 1e-9, TRAVEL_STEP):
                if (a ^ b.translate((v * t).tolist())).volume() > 0.02: free = float(t); break
            res[name] = (free, None if free is None else max((a ^ b.translate((v * (free + e)).tolist())).volume() for e in (0.5, 1.0)))
        pulls = [res[n][1] for n in ("back", "back_up", "back_down") if res[n][1] is not None]
        out.append(dict(free=None if res["back"][0] is None else round(res["back"][0], 2), catch=round(float(min(pulls)), 2) if len(pulls) == 3 else None,
                        loose=[n for n, r in res.items() if r[0] is None]))
    return out


def _mid(p):
    return float(np.mean([p.bounds[0][0], p.bounds[1][0]]))


def catch_notes(C, names):
    """What catches() found, as notes: a joint that can slide apart, and a head held by much less lip than the body."""
    out = [f"JOINT J{k + 1} ({names[k]}-{names[k + 1]}) is not captive: sliding it {', '.join(c['loose'])} meets nothing within {TRAVEL_MAX:g} mm" for k, c in enumerate(C) if c["loose"]]
    body = [c["catch"] for c in C[1:] if c["catch"] is not None]
    if C and C[0]["catch"] is not None and body:
        med = float(np.median(body))
        if C[0]["catch"] < WEAK * med: out.append(f"THE HEAD MAY PULL OFF: its joint is held by {C[0]['catch']:.1f} mm3 of lip, the body joints by {med:.1f}")
    return out
