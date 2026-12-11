"""stops.py -- curl stops cut into finished pieces (11 Dec 2026).

A joint of the isopod kit curls until the foot of its neck (on the piece behind) meets the rear edge of the socket floor
(on the piece ahead), at the bed, at the midline: 36 degrees as the kit is. A PAD added to the piece ahead, on that
edge, stops the joint sooner. The pad is what is left of a box over the gap after the foot has swept from the joint's
back-bend stop through the curl asked for -- the same sweep body.relieve_head_joint cuts with, here keeping material
instead of removing it. The ball, the neck and the socket are not changed, and nothing is added that a piece touches at
rest or on the way to its stop.

This runs on the build's FINISHED pieces (print mm), after body.build, so it is not part of the builder's source hash:
an animal with no radius of curvature builds exactly as before, from the same cache. Method and numbers: Research
project, claude/curl-stop-test-2026-12-11.md and claude/joint-library-2026-12-11.md (mesh only; no padded joint had been
printed when this was written -- web/app.py marks every such joint T until blueprint.CURL_PRINTED says otherwise)."""
import math
import numpy as np, trimesh
from manifold3d import Manifold, Mesh

TOL = 0.2            # mm3 of overlap (beyond the rest pose's) that counts as two pieces meeting
STEP = 0.25          # deg between the poses of the sweep
LEAD = 1.05          # deg: the sweep ends this far short of the stop asked for, so the MEASURED stop (TOL of overlap) lands on it
KIT_REF = 0.5784     # the kit scale the box sizes below were measured at (the ptychopariid, 11 Dec 2026); they scale with the kit


def _man(m):
    t = m.copy(); t.merge_vertices()
    return Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def _tri(w):
    """Manifold -> trimesh as mesh.from_manifold does it: the solid's own indexing, not re-merged by position (re-merging
    welds vertices that only coincide, and a closed piece then reads as open)."""
    me = w.to_mesh(); return trimesh.Trimesh(np.asarray(me.vert_properties, np.float64)[:, :3], np.asarray(me.tri_verts, np.int64), process=False)


def _box(lo, hi):
    return Manifold.cube([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]).translate([float(v) for v in lo])


def _rot(deg, yc, zc):
    """Curl of the piece behind about a joint's pivot (body.pose's sign: positive = the chain behind turns down)."""
    return trimesh.transformations.rotation_matrix(math.radians(-deg), (1, 0, 0), (0, yc, zc))[:3, :]


def joint_stop(a, b, yc, zc, sign=+1, hi=75.0):
    """How far piece b (behind) turns about (yc, zc) before it meets piece a (ahead), to 0.1 deg, and the box of the
    contact [x0, x1, y0, y1, z0, z1] relative to the pivot (None when they never meet below hi)."""
    rest = float((a ^ b).volume())
    hit = lambda d: a ^ b.transform(_rot(sign * d, yc, zc))
    met = lambda d: float(hit(d).volume()) > TOL + rest
    d = 0.0
    while d < hi and not met(d + 3.0): d += 3.0
    if d >= hi: return float(hi), None
    lo, up = d, d + 3.0
    for _ in range(6):
        mid = 0.5 * (lo + up); (lo, up) = (lo, mid) if met(mid) else (mid, up)
    ov = hit(up + 1.0)
    if ov.is_empty(): return round(lo, 1), None
    bb = ov.bounding_box()
    return round(lo, 1), [bb[0], bb[3], bb[1] - yc, bb[4] - yc, bb[2] - zc, bb[5] - zc]


def apply(pieces, pivots, angles, kit, own_stop=36.0):
    """Cut curl stops into a built animal. pieces: its meshes in print mm, head first; pivots: [(y, z)] per joint;
    angles: the stop asked of each joint (deg), or None to leave that joint as built; kit: the joint kit, x the isopod's.
    Returns (pieces, report): the pieces with pads on the ones ahead of each stopped joint, and per joint
    {joint, asked, pad_mm3, measured, whole, as_built} or {joint, asked, left: why it was left as built}. `measured` is
    the padded joint's stop on the kit and the plates within 15 mm of the midline; `whole` is its stop on the two whole
    pieces, which is lower when something away from the kit (a spine, a pleural tip) meets first. All before the download's
    clearance cut, which does not reach the pad (it opens gaps under 0.14 mm x the kit; the pad stands 0.5 mm or more off)."""
    k0 = float(kit) / KIT_REF; half = 15.0 * k0; reach = 22.0 * k0
    W = {}
    def whole(i):
        if i not in W: W[i] = _man(pieces[i])
        return W[i]
    out = list(pieces); report = []; cache = {}
    for k, ask in enumerate(angles):
        row = dict(joint=k, asked=None if ask is None else float(ask))
        if ask is None or ask >= own_stop - 0.5 or k + 1 >= len(pieces):
            row["left"] = "as built"; report.append(row); continue
        yc, zc = float(pivots[k][0]), float(pivots[k][1])
        try:
            near_joint = _box((-half, yc - reach, -10.0), (half, yc + reach, 1e4))   # the kit and the plates over it, either side of this joint: all a stop is measured on
            a, b = whole(k) ^ near_joint, whole(k + 1) ^ near_joint
            if a.is_empty() or b.is_empty(): row["left"] = "no kit at the midline"; report.append(row); continue
            own, w = joint_stop(a, b, yc, zc)
            row["as_built"] = own
            if w is None or own <= ask + 0.5: row["left"] = "its own stop is already at or under the one asked"; report.append(row); continue
            x0, x1, y0, y1, z0, z1 = w
            if not ((x1 - x0) < 9.0 * k0 and abs(0.5 * (x0 + x1)) < 1.0 * k0 and z1 < 0):
                row["left"] = "it does not stop on the neck"; report.append(row); continue
            back = joint_stop(a, b, yc, zc, sign=-1, hi=30.0)[0]
            sig = tuple(round(v, 1) for v in (x0, x1, y0, y1, z0, z1, zc, back, ask))
            if sig in cache:
                pad = cache[sig][0].translate([0.0, yc - cache[sig][1], 0.0])
            else:
                ztop = zc + z1; ye = yc + y1                        # the socket floor's height at the contact; the contact's rear side
                gap = _box((x0 + 0.1 * k0, yc + y0 - 0.8 * k0, 0.0), (x1 - 0.1 * k0, ye + 4.0 * k0, ztop))
                band = whole(k + 1) ^ _box((x0 - 0.05, ye, -0.5), (x1 + 0.05, ye + 6.0 * k0, ztop + 0.05))   # the neck's foot: this height band, the neck's width
                if band.is_empty(): row["left"] = "no neck found at the contact"; report.append(row); continue
                near = whole(k + 1) ^ _box((x0 - 3.0 * k0, ye - 3.0 * k0, -0.5), (x1 + 3.0 * k0, ye + 7.0 * k0, ztop + 3.0 * k0))
                mover = band.hull() + near                          # the foot with its slit filled, and the real piece around it (the ball over the floor)
                pad = gap                                           # the foot is taken out of the box pose by pose (as body.relieve_head_joint does): the
                for d in np.arange(-back, float(ask) - LEAD + 1e-9, STEP):   # union of the poses first is the same solid, a hundred times slower
                    pad = pad - mover.transform(_rot(float(d), yc, zc)); pad.num_tri()
                cache[sig] = (pad, yc)
            joined = whole(k) + pad
            main = max(joined.decompose(), key=lambda m: m.volume()); added = float(main.volume() - whole(k).volume())
            if added < 0.05: row["left"] = "nothing was left of the pad"; report.append(row); continue
            measured = joint_stop(main ^ near_joint, b, yc, zc)[0]
            if abs(measured - ask) > 2.0: row["left"] = f"the pad stopped it at {measured}, not {ask}"; report.append(row); continue
            W[k] = main; out[k] = _tri(main)
            row.update(pad_mm3=round(added, 2), measured=measured)
            if k > 0:                                               # and on the two whole pieces: a contact away from the kit (a spine, a pleural tip) may stop the joint sooner.
                row["whole"] = joint_stop(main, whole(k + 1), yc, zc)[0]   # (not for the head joint: the head is twenty times the triangles, and it is never padded -- its own stop is not the neck)
        except Exception as ex:                                     # a joint that cannot be padded stays as built; the build goes on
            row["left"] = f"error: {str(ex)[:80]}"
        report.append(row)
    return out, report
