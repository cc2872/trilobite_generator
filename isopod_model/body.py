"""
isopod_model/body.py (was scripts/iso_body.py): the print body built the isopod way (28 Sep 2026). A print build
beside assemble's, not a joint module: it has to see neighbouring parts, so it builds the whole chain at once. Nothing
in anatomy/, joints/, the instrument or the site changes. Normally run through isopod_model/build.py.

    python isopod_model/body.py [out_dir] [--preset NAME] [--head isopod|generator]

Why: the ball build (joints/ball.py through assemble) trims every part to one pitch with box cuts, replaces the lower
front of every part across the whole width, and then restores the trimmed plates by subtracting the posed
neighbours at a handful of angles. That is what made it jagged: square pleural tips, stair-stepped plates, knife-thin
shards, loose flakes.

Here every part is drawn once, whole, as a height-field solid over its own anatomy plan (the generator's surface,
untouched), in the ball build's rest placement:
  * behind its rear joint plane a part is a PLATE (its own surface, WALL thick), lying over the next part's lip;
  * the lip sits under the plate on an air gap that stays at least GAP_Z through the whole curl (the isopod's wedge,
    computed: the lip is swept about the pivot to CURL and kept under the plate at every step);
  * below the lip the part ahead ends in a column face, the part behind starts on a column face behind the pivot
    (the isopod's columns and the gap between them);
  * THE MIDDLE-BOTTOM IS THE ISOPOD'S, copied (28 Sep 2026): the strip |x| <= ISO_W below ISO_ZC of the isopod's
    segment piece (column, ball with its slit and neck, socket, fork), from assets/isopod, at the isopod's own size in
    the print (the build is scaled by 18 / pitch on export, the isopod's pitch). Each part gets the socket half at
    its rear and the ball half at its front, placed on the joint, so the ball sits in the socket exactly as in the
    isopod; the pivot is the isopod ball's centre.
Checks: every part watertight and one piece; neighbours apart at rest and through the curl.
"""
import os, sys, math, argparse, gc, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, trimesh
from anatomy import organic as _OR
import schema, mesh as M
from anatomy import head as HEAD, thorax as THORAX, tail as TAIL
from anatomy.common import curved_spine, prong, smoothstep
from joints import ball as BALL
from manifold3d import Manifold, OpType, Mesh as _MMesh

WALL = 2.0          # plate thickness behind a part's rear joint plane (model mm)
GAP_Z = 0.5         # least air gap between a plate and the lip under it, through the curl (model mm)
CURL = 30.0         # every joint is CLEARED to this angle (the printed joint moves on its own; a hand can bend any joint). The enrolment
                    # POSE (reading, sheet, viewer) follows kinematics.profile instead: head joint most, log decay behind (17 Oct 2026)
CURL_CLEAR_STEP = 3.0   # angular step for the head/segment clearance sweep (deg). 1.5 was exact-ish but doubled the
                        # boolean count; 3.0 halves it. If the curl check ever flags a sliver, lower this or widen the dilation.
LIP_MIN = 0.8       # thinnest lip kept (model mm)
WALL_SNAP = True    # 6 Dec 2026: the step from solid to plate at a part's rear joint plane is ONE plane -- cut there (_plate_cutter), not
                    # left to the grid. False = as built until then: the step fell between two grid rows, at a different place in each
                    # column (a striped wall under the plate, and a groove at each end of it)
STRIP_PAST = 0.3    # the joint strip is cleared this far behind a part's rear face before the kit goes in (model mm)
HEAD_JOINT_DEG = 50.0   # the cephalon joint J1 is relieved to turn this far (deg): Esteve et al. 2017 measure about 45 at the head
                        # joint, the kit alone stops at 36 (the neck's foot swings into the column base of the piece ahead). The
                        # head piece alone is cut where seg0's kit sweeps through between CURL and this angle (17 Oct 2026).
BISECT_STEPS = 14   # the lip's curl bisection: 14 halvings of a ~20 mm range settle it to 0.002 mm (was 24, to 2e-6 mm;
                    # 11 Oct 2026, with Claire's verdict: the cutters and the lip pass cost 40 % less)
WORKERS = max(1, min(4, int(os.environ.get("TRILO_WORKERS", os.cpu_count() or 1))))   # forked workers for the cutters, the head sweep and the
                                                                                        # clearances; TRILO_WORKERS=1 runs everything inline
CUTTER_MAX_POINTS = 150_000   # the front cutter's grid: 0.1 mm steps up to this many points (the default preset's 140k),
                              # coarser beyond (11 Oct 2026: a 600 mm wide row made a 600k-point cutter and ran out of memory)
HEAD_MAX_POINTS = 400_000     # the head's ray grids (its rear cut, its underside), likewise (the default head: 13k and 38k)


def _grid_step(step, w, h, max_points=HEAD_MAX_POINTS):
    """The grid step that keeps a w x h mm grid under max_points: `step` itself for every ordinary animal, coarser
    for a giant one (a 600 mm head at 0.25 mm was 5.8 M rays: out of memory in the head, before any part)."""
    n = (w / step + 1) * (h / step + 1)
    return step if n <= max_points else math.sqrt(w * h / max_points)
# 8 Dec 2026: the thoracic segments are smooth plates far from the joints (fixed-resolution ball/socket assets) and the
# eyes (their own solids), and there are many of them. Their grid was 161x61, ~3x the REF_NU=53 reference the shape is
# defined on; the smoothing length auto-scales with density (mesh.sample_grid), so a coarser segment grid drops triangles
# WITHOUT changing the plate's shape. Head and tail stay fine (eyes, sutures, horns, pygidial ribs). Measured A/B on a
# default animal: ~-57% segment triangles (-23% overall, 503k->386k), ~20% faster full build (111s->88s), still
# watertight, joints/eyes unchanged, segments visually smooth.
GRID = {"head": (241, 121), "seg": (101, 41), "tail": (241, 121)}

# the isopod's middle-bottom (asset mm, the asset's work frame: midline x = 0, bed z = 0)
ISO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "isopod", "giant_isopod_main_itbefred.stl")
ISO_PIECE = 3       # the segment piece copied (ball at its front, socket at its rear)
ISO_W = 15.0        # the strip's half-width: the middle block (|x| <= 12.4) and the fork, cut in the empty slot beside
ISO_ZC = 20.0       # the strip's top: ball, neck, socket and fork are all below 13.5
ISO_YM = 91.0       # where piece 3's strip is split into its ball half and socket half (its column is prismatic here)
ISO_OVER = 0.4      # the halves overlap by this much past the split (the column is prismatic there)
ISO_PITCH = 18.0    # joints/ball.py's ISO_PITCH: the build is exported at 18 / pitch, so s = pitch / 18 below


_ISO_MESH = None
def _force(man):
    """Materialise a lazy manifold3d CSG node (the guard joints/ball._force gives), WITHOUT the trimesh round trip and
    the component decomposition it did on every step (11 Oct 2026: that was 42 s of a 103 s build). Slivers are
    dropped once per part at the end (from_manifold + clean_parts), not after every boolean."""
    man.num_vert(); return man


def _iso_load():
    """The 25 MB isopod asset, loaded from disk once and reused (iso_kit and isopod_head both need it). Returns a
    fresh copy each call so callers can translate/split without corrupting the cache."""
    global _ISO_MESH
    if _ISO_MESH is None: _ISO_MESH = trimesh.load(ISO)
    return _ISO_MESH.copy()


def _iso_frame():
    """The copied isopod pieces (piece ISO_PIECE and the next) and the two ball centres, in the asset's work frame."""
    m = _iso_load(); z0 = m.bounds[0][2]; xc = 0.5 * (m.bounds[0][0] + m.bounds[1][0])
    m.apply_translation((-xc, 0, -z0))
    parts = sorted(m.split(only_watertight=False), key=lambda p: p.bounds[0][1])
    def centre(p):                                                          # as crescent_head.ball_centre
        y_hi = p.bounds[0][1] + 13; o = []
        for dx in (3.5, 4.0, 4.5, 5.0):
            for d in p.section(plane_origin=(dx, 0, 0), plane_normal=(1, 0, 0)).discrete:
                c = d.mean(0)
                if d[:, 1].max() < y_hi and 2 < c[2] < 13: o.append(c[1:])
        return np.array([0.0, *np.mean(o, 0)])
    A, B = parts[ISO_PIECE], parts[ISO_PIECE + 1]
    cf, cr = centre(A), centre(B)
    # column faces, measured 8 mm off the midline (clear of the ball and fork): the socket piece's rear face and the
    # ball piece's front face
    def hits(p, x):
        loc, _, _ = p.ray.intersects_location([(x, cr[1] - 20, 3.0)], [(0, 1.0, 0)]); return np.sort(np.asarray(loc).reshape(-1, 3)[:, 1])
    rear = hits(A, 8.0); rear = rear[rear < cr[1] + 3].max() - cr[1]
    front = hits(B, 8.0)[0] - cr[1]
    return A, cf, cr, rear, front


def iso_kit(P, s=None, kit=1.0):
    """The isopod strip halves, scaled to the model (s = pitch / 18, or the given model-mm-per-print-mm), each in its
    own joint frame (the ball centre at y = 0, z at scale): 'ball' = piece's front half (ball, neck, column front),
    'socket' = its rear half (column rear, socket, fork). Plus the joint numbers in model mm."""
    A, cf, cr, rear, front = _iso_frame()
    if s is None: s = 1.0 / BALL.model_scale(P)                            # = pitch / 18
    def cut(y0, y1):
        box = M.to_manifold(M.box(2 * ISO_W, y1 - y0, ISO_ZC + 1.0, at=(0, y0, -1.0), align=("c", "min", "min")))
        return M.from_manifold(M.to_manifold(A) ^ box)
    g = s * float(kit)                                                     # 25 Oct 2026: the kit's geometry at `kit` x the isopod's print size;
    ball = cut(cf[1] - 12.0, ISO_YM + ISO_OVER); ball.apply_translation((0, -cf[1], 0)); ball.apply_scale(g)   # s stays the model->print scale
    sock = cut(ISO_YM - ISO_OVER, cr[1] + 12.0); sock.apply_translation((0, -cr[1], 0)); sock.apply_scale(g)
    return dict(ball=ball, socket=sock, s=s, kit=float(kit), zp=cr[2] * g, col_rear=rear * g, col_front=front * g,
                ball_start=(-12.0) * g, ball_end=(ISO_YM + ISO_OVER - cf[1]) * g,
                sock_start=(ISO_YM - ISO_OVER - cr[1]) * g, sock_end=12.0 * g, w=ISO_W * g, zc=ISO_ZC * g)


def placed_plans(P):
    """[(name, module, plan, y_offset)] in chain order, at the rest placement of the ball pose."""
    n = int(P["segCount"]); T = BALL.pose(P, [0.0] * (n + 1))
    out = [("head", HEAD, HEAD.plan(P), T[0][1, 3])]
    for i in range(n): out.append((f"seg{i}", THORAX, THORAX.plan(P, i), T[i + 1][1, 3]))
    out.append(("tail", TAIL, TAIL.plan(P), T[n + 1][1, 3]))
    return out


def pivots(plans, J, K):
    """Joint k (between part k and k+1): the pivot (y, z), the ball centre. The isopod's socket-piece column rear face
    goes on part k's rear face (the joint plane less half the axial gap)."""
    ga = J["gap_axial"]
    return [(plans[k + 1][3] - 0.5 * ga - K["col_rear"], K["zp"]) for k in range(len(plans) - 1)]


def top_world(S, off):
    return lambda x, y: S["zfun"](np.abs(np.asarray(x, float)), np.asarray(y, float) - off)


def _rear_edge(S, off, ax):
    """y of a part's rear outline edge at |x| (world)."""
    us = np.linspace(0, 1, 201); pts = np.array([S["outline"](u, 1.0) for u in us]); pts2 = np.array([S["outline"](u, 0.0) for u in us])
    xr = np.abs(pts[:, 0]); yr = np.maximum(pts[:, 1], pts2[:, 1]) + off
    o = np.argsort(xr); return np.interp(ax, xr[o], yr[o], right=-1e9)


def _snap_rows(y, yr, eps=0.02, cols=None):
    """The grid's rows with one moved onto the plane y = yr and the next just behind it, in every column the plane
    crosses with at least two rows to spare (cols: only where True). Each column is taken the way its own rows run,
    front to rear or rear to front; a column that runs both ways (an outline folded on itself) is left as it is."""
    d = np.diff(y, axis=0); up = (d >= 0).all(0); down = (d <= 0).all(0) & ~up; out = y.copy()
    for which, flip in ((up, False), (down, True)):
        if cols is not None: which = which & np.asarray(cols, bool)
        idx = np.nonzero(which)[0]
        if not len(idx): continue
        yy = (y[::-1] if flip else y)[:, idx].copy(); nv = yy.shape[0]
        j = (yy <= yr).sum(0) - 1; c = np.nonzero((j >= 1) & (j < nv - 2))[0]
        yy[j[c], c] = yr; yy[j[c] + 1, c] = yr + eps
        out[:, idx] = yy[::-1] if flip else yy
    return out


def _plate_cutter(xs, y, top, bot, plate, yr):
    """What comes out from under a part behind its rear joint plane: from below the bed up to the plate's underside (bot where
    the part is a plate), on rows of its own that start ON the plane y = yr and run straight back past the rear edge. Cutting
    with it makes the step from solid to plate one plane whatever way the part's own grid runs there. Columns with under two
    rows behind the plane are not cut (they stay solid to their own rear edge). None when the grid's rows do not all run front
    to rear, or there is nothing to cut: the part is then built as before."""
    if (np.diff(y, axis=0) < 0).any(): return None
    nv = y.shape[0]; yb = y[-1]; n_b = plate.sum(0)
    idx = np.nonzero((n_b >= 2) & (yb - yr > 0.3))[0]
    if len(idx) < 2: return None
    under = np.where(plate, bot, top - WALL); m = int(min(nv, max(4, n_b[idx].max() + 1))); t = np.linspace(0, 1, m)[:, None]; out = []
    for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
        if len(run) < 2: continue
        Y = yr + (yb[run] + 0.5 - yr)[None, :] * t
        X = np.stack([np.interp(Y[:, i], y[:, c], xs[:, c]) for i, c in enumerate(run)], axis=1)
        Z = np.stack([np.interp(Y[:, i], y[:, c], under[:, c]) for i, c in enumerate(run)], axis=1)
        Z = np.where(Z > 1e-6, Z, -0.9)                                      # where the plate is solid to the bed (a thin margin) nothing is cut
        out.append(M._closed(np.c_[X.ravel(), Y.ravel(), Z.ravel()], np.c_[X.ravel(), Y.ravel(), np.full(X.size, -1.0)], m, len(run)))
    return out or None


def _turn(y, z, pv, a):
    """(y, z) turned about the pivot by a curl of a degrees (the part behind goes down)."""
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); dy, dz = y - pv[0], z - pv[1]
    return pv[0] + dy * c + dz * s, pv[1] - dy * s + dz * c


def part_top(k, plans, J, PV, x, y, zs=None, U=None):
    """Part k's top at world (x, y): its anatomy surface (zs if given), and where it lies under the plate of the part
    ahead, the highest z that stays GAP_Z under that plate at every step of the curl to CURL (bisection).
    U: the underside of the part ahead as a function (x, y) -> z (+inf where there is none), when that part is not
    drawn from its plan (the isopod head)."""
    name, mod, S, off = plans[k]; ax = np.abs(x)
    top = top_world(S, off)(x, y) if zs is None else zs.copy()
    if k == 0: return top
    _, _, Sp, offp = plans[k - 1]; pv = PV[k - 1]; zp_top = top_world(Sp, offp)
    if U is None:
        y_end = _rear_edge(Sp, offp, ax) + 0.3
        under = y <= y_end
        if not under.any(): return top
        y_end_u = y_end[under]
        U = lambda x_, y_: np.where(y_ <= y_end_u, zp_top(x_, y_) - WALL, np.inf)
    else:
        under = np.isfinite(U(x, y))
        if not under.any(): return top
    xu, yu, tu = x[under], y[under], top[under]                            # the bisection runs on the lip points only
    def ok(z):                                                              # (11 Oct 2026: same arithmetic, a fifth of the points)
        good = np.ones_like(z, bool)
        for a in np.linspace(0.0, CURL, 11):
            ya, za = _turn(yu, z, pv, a)
            good &= za <= U(xu, ya) - GAP_Z                                 # +inf: not under the plate
        return good
    hi = tu.copy(); lo = np.full_like(tu, pv[1] - 5.0)
    fine = ok(hi)
    for _ in range(BISECT_STEPS):
        mid = 0.5 * (lo + hi); g = ok(mid)
        lo = np.where(g, mid, lo); hi = np.where(g, hi, mid)
    lim = np.where(fine, tu, lo)
    out = top.copy(); out[under] = np.minimum(tu, lim)
    return out


def sample_plan(S, nu, nv):
    """mesh.sample_grid for a plan, bit for bit, but vectorised when the plan's outline is u * X_tip across and the
    front/rear edges along (every thorax/rows plan: outline(u, v) = (u X_tip, yf + v (yr - yf))). The head and tail
    plans go through mesh.sample_grid itself. 11 Oct 2026: the per-point Python loop was 16 s of a 103 s build."""
    if "edges" not in S or "X_tip" not in S:                                   # 9 Nov 2026: a plan's detail field (the tail's rib fan,
        return M.sample_grid(S["outline"], S.get("zfun_base", S["zfun"]), nu, nv, detail=S.get("detail"))   # the classic head's sutures) is added after the blur
    if nu % 2 == 0: nu += 1
    passes = max(1, int(round(2 * ((nu - 1) / (M.REF_NU - 1)) ** 2)))
    mid = nu // 2
    us = np.array([-1 + 2 * i / (nu - 1) for i in range(mid, nu)]); x = us * S["X_tip"]
    yf, yr = S["edges"](np.abs(x)); yf = np.asarray(yf, float); yr = np.asarray(yr, float)
    v = np.array([j / (nv - 1) for j in range(nv)])[:, None]
    xs = np.zeros((nv, nu)); ys = np.zeros((nv, nu))
    xs[:, mid:] = x[None, :]; ys[:, mid:] = yf[None, :] + v * (yr[None, :] - yf[None, :])
    xs[:, :mid] = -xs[:, nu - 1:mid:-1]; ys[:, :mid] = ys[:, nu - 1:mid:-1]; xs[:, mid] = 0.0
    zs = S["zfun"](np.abs(xs.ravel()), ys.ravel()).reshape(nv, nu)
    for _ in range(passes):
        zp = np.pad(zs, 1, mode="edge"); zs = 0.25 * zp[1:-1, :-2] + 0.5 * zp[1:-1, 1:-1] + 0.25 * zp[1:-1, 2:]
        zp = np.pad(zs, 1, mode="edge"); zs = 0.25 * zp[:-2, 1:-1] + 0.5 * zp[1:-1, 1:-1] + 0.25 * zp[2:, 1:-1]
    zs[:, :mid] = zs[:, nu - 1:mid:-1]
    for j in (0, nv - 1):
        if np.ptp(xs[j]) < 1e-9 and np.ptp(ys[j]) < 1e-9: zs[j, :] = zs[j].mean()
    for i in (0, nu - 1):
        if np.ptp(xs[:, i]) < 1e-9 and np.ptp(ys[:, i]) < 1e-9: zs[:, i] = zs[:, i].mean()
    return xs, ys, zs


def roll_edges(xs, ys, top, bot, strip_w, k):
    """Organic rule 6 (anatomy/organic.py; 1 Nov 2026) on a part's grid (rows v front .. rear, columns u across): every
    free edge of the plan -- the front and rear outline of each column, and the two ends -- is rolled. A solid part's
    top falls through a quarter round of up to EDGE_R (never more than a third of the column's width, so a spine is not
    rolled flat); a plate lifted off the bed gets a bullnose (top down, underside up, 0.6 left at the edge). The joint
    column (|x| <= strip_w + 1) keeps its front and rear faces as they are."""
    width = ys[-1:, :] - ys[:1, :]
    d_v = np.minimum(ys - ys[:1, :], ys[-1:, :] - ys)
    d_u = np.minimum(np.abs(xs - xs[:, :1]), np.abs(xs[:, -1:] - xs))
    plate = bot > 1e-6
    R = np.where(plate, np.maximum(0.5 * (top - bot) - 0.3, 0.0), np.minimum(np.minimum(_OR.EDGE_R, 0.5 * top), width / 3.0))
    sw = (strip_w or 0.0) + 1.0
    drop = np.maximum(_OR.edge_drop(d_v, R, k) * smoothstep(sw, sw + 3.0, np.abs(xs)), _OR.edge_drop(d_u, R, k))   # eased in beside the column
    return top - drop, np.where(plate, bot + drop, bot)


def build_part(k, plans, P, J, PV, U=None, shell=False, strip_w=None):
    """Part k as a height-field solid: top = part_top, bottom = the bed, a WALL-thick plate behind its rear joint
    plane. shell=True (the rows model): a WALL-thick slab everywhere except the joint strip |x| <= strip_w, which
    stays solid to the bed for the isopod's column."""
    name, mod, S, off = plans[k]
    kind = "head" if name == "head" else ("tail" if name == "tail" else "seg")
    nu, nv = GRID[kind]
    if shell and kind != "head": nv = max(nv, int(S["d"] / 0.7) | 1)        # long fused pieces keep ~0.7 mm rows
    xs, ys, zs = sample_plan(S, nu, nv)                                     # the generator's own smoothing (mesh.sample_grid, vectorised)
    y = ys + off; ga = J["gap_axial"]
    top = part_top(k, plans, J, PV, xs, y, zs, U if k == 1 else None)
    bot = np.zeros_like(top); plate = None
    if shell and kind != "head":
        yr = plans[k + 1][3] - 0.5 * ga if k < len(plans) - 1 else np.inf
        if WALL_SNAP and np.isfinite(yr): y = _snap_rows(y, yr, cols=np.abs(xs).max(0) <= (strip_w or 0.0) + 1.0)   # the column strip's rear face
        bot = np.where((np.abs(xs) > (strip_w or 0.0) + 1.0) | (y > yr), top - WALL, bot)   # the slab everywhere; the column strip
                                                                               # stays solid to the bed only ahead of the rear joint plane
    elif k < len(plans) - 1:
        yr = plans[k + 1][3] - 0.5 * ga
        plate = y > yr
        bot = np.where(plate, top - WALL, bot)                              # the plate behind the rear joint plane
    k_or = _OR.strength()
    if k_or > 0 and kind != "head" and not shell: top, bot = roll_edges(xs, ys, top, bot, strip_w, k_or)
    bot = np.clip(np.minimum(bot, top - 0.6), 0.0, None)
    top = np.maximum(top, bot + 0.6)
    cutters = _plate_cutter(xs, y, top, bot, plate, yr) if (WALL_SNAP and plate is not None) else None
    if cutters: bot = np.where(plate, 0.0, bot)                             # solid to the bed, then the underside is cut out from the plane back
    T = np.c_[xs.ravel(), y.ravel(), top.ravel()]; B = np.c_[xs.ravel(), y.ravel(), bot.ravel()]
    part = M._closed(T, B, zs.shape[0], zs.shape[1])
    if cutters:
        w = M.to_manifold(part)
        for c in cutters: w = w - M.to_manifold(c)
        part = M.from_manifold(_force(w))
    return part


def front_cutter(k, plans, J, PV, K, step=0.1, U=None):
    """What part k (k > 0) loses at its front: everything ahead of its column face (the isopod's, col_front behind the
    pivot) below the pivot, and ahead of the pivot below a lip where the plate would leave that lip thinner than
    LIP_MIN (a smooth, steep edge). What remains ahead of the column is the lip, above the pivot."""
    name, mod, S, off = plans[k]; pv = PV[k - 1]; yF = pv[0] + K["col_front"]; zp = pv[1]
    us = np.linspace(-1, 1, 401); W = max(abs(S["outline"](u, v)[0]) for u in us for v in (0.0, 0.5, 1.0)) + 2.0
    y0 = off - 2.0; y1 = yF
    if (2 * W / step) * ((y1 - y0) / step + 2) > CUTTER_MAX_POINTS:        # huge parts: a coarser step, not a 10^6-point grid
        step = math.sqrt(2 * W * (y1 - y0) / CUTTER_MAX_POINTS)
    X, Y = np.meshgrid(np.arange(-W, W + 1e-9, step), np.linspace(y0, y1, int((y1 - y0) / step) + 2))
    t = part_top(k, plans, J, PV, X, Y, None, U if k == 1 else None) - zp
    Z = zp + np.clip((LIP_MIN - t) * 20.0, 0.0, 60.0)
    T = np.c_[X.ravel(), Y.ravel(), Z.ravel()]; B = np.c_[X.ravel(), Y.ravel(), np.full(X.size, -1.0)]
    return M._closed(T, B, X.shape[0], X.shape[1])


def paste_middle(parts, plans, PV, K, skip=()):
    """The isopod's middle-bottom into every part: our strip |x| <= w below zc (ahead of the plate) goes, the isopod's
    goes in: the socket half at each part's rear joint, the ball half at its front joint. skip: repeats (copied after)."""
    n = len(plans)
    for k in range(n):
        if k in skip: continue
        m = M.to_manifold(parts[k])
        y_from = PV[k - 1][0] + K["ball_start"] if k > 0 else None
        y_to = PV[k][0] + K["col_rear"] if k < n - 1 else None             # = the part's rear face: the plate stays
        if y_from is None: y_from = PV[k][0] + K["sock_start"]              # head: only its socket half
        if y_to is None: y_to = PV[k - 1][0] + K["ball_end"]                # tail: only its ball half
        # the strip is cut to STRIP_PAST beyond the rear face: the height field's step from solid to plate at the joint
        # plane is one grid row wide (a sloped face), and that sliver sat in the slot the next neck runs through
        # (11 Oct 2026: a 0.04 mm skin, 0.25 mm3, on a fused piece whose grid phase put the slope inside the slot)
        y_cut = y_to + (STRIP_PAST if k < n - 1 else 0.0)
        m = m - M.to_manifold(M.box(2 * K["w"], y_cut - y_from, K["zc"] + 1.0, at=(0, y_from, -1.0), align=("c", "min", "min")))
        if k > 0: m = m + M.to_manifold(K["ball"].copy().apply_translation((0, PV[k - 1][0], 0)))
        if k < n - 1: m = m + M.to_manifold(K["socket"].copy().apply_translation((0, PV[k][0], 0)))
        parts[k] = M.from_manifold(_force(m))


def head_ornaments(P, S, head):
    """The head's own ornaments (eyes, genal arms, occipital spine, prongs), as assemble unions them."""
    for name, solids, how in HEAD.ornaments(P, S):
        for s in solids:
            head = M.union(head, s, M.mirror_x(s)) if how == "mirror" else M.union(head, s)
    return head


HEAD_FILL = (16.0, 20.0, 30.0)   # isopod-head rear middle rebuilt before the socket half goes in: half-width, length ahead
                                 # of the rear face, height (print mm)
HEAD_HEIGHT = 0.85               # head top / the tallest thorax piece's top, times the preset's headRelief (the isopod's
                                 # own head: 29.3 / 36.8 = 0.80)
HEAD_RIM = 0.15                  # the rim's height / the head's crown height (below it the dome curve does not reach)
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "source", "cache")


def face_of(P, extra=None):
    """The crescent head's face from the generator's own parameters (head_crescent.FACE was set from the default
    preset's values, so the default preset gives the approved face exactly)."""
    f = dict(eye_size=float(P["eyeSize"]), eye_pos=float(P["eyePos"]), eye_height=float(P["eyeHeight"]),
                eye_lat=float(P["eyeLat"]), glab_inflate=float(P["glabInflate"]), glab_rise=float(P["glabRise"]),
                glab_front=float(P["glabFront"]), glab_lobes=int(P["glabLobes"]))   # nose shape + furrow pairs: were defaulting, now live on the print model (head_crescent._z reads them)
    if float(P.get("sutureDepth", 0.0)) > 1e-9:                             # 2 Oct 2026: the facial suture and the eye ridge, on the crescent as on
        f.update(suture_end=float(P["sutureEnd"]), suture_depth=float(P["sutureDepth"]))   # the classic head. Added only when set, so a face
    if float(P.get("eyeRidge", 0.0)) > 1e-9: f.update(eye_ridge=float(P["eyeRidge"]))      # without them keeps its key in source/cache.
    if extra: f.update(extra)                                               # a head style's sculpt keys (head_styles.py)
    return f

BASE_FACE_KEYS = ("eye_size", "eye_pos", "eye_height", "eye_lat", "glab_inflate", "glab_rise", "glab_front", "glab_lobes")


def head_piece(face):
    """crescent_head.head_piece for this face, cached on disk by the face's values."""
    import hashlib, json as _json
    key = hashlib.md5(_json.dumps(face, sort_keys=True).encode()).hexdigest()[:12]
    f_npz, f_js = os.path.join(CACHE, f"head_{key}.npz"), os.path.join(CACHE, f"head_{key}.json")
    if os.path.exists(f_npz):                                               # exact vertices (an STL round trip is not watertight)
        d = np.load(f_npz); return trimesh.Trimesh(d["v"], d["f"], process=False), _json.load(open(f_js))
    import crescent_head as CH
    head, info = CH.head_piece(face); os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(f_npz, v=head.vertices, f=head.faces)
    info = dict(face=face, k=float(info["k"]), y_w=float(info["y_w"]), y_face=float(info["y_face"]), eye=[float(v) for v in info["eye"]])
    _json.dump(info, open(f_js, "w"), indent=1); return head, info


def _surface_z(mesh, x, y, search=0.0):
    """Top surface height at (x, y); with search > 0, the nearest hit within that radius if (x, y) itself misses."""
    for r in ([0.0] + (list(np.linspace(0.25, search, 8)) if search > 0 else [])):
        for a in ([0.0] if r == 0 else np.linspace(0, 2 * np.pi, 12, endpoint=False)):
            loc, _, _ = mesh.ray.intersects_location([(x + r * np.cos(a), y + r * np.sin(a), 1e3)], [(0, 0, -1.0)])
            loc = np.asarray(loc).reshape(-1, 3)
            if len(loc): return float(loc[:, 2].max())
    return None


def isopod_head(P, plans, J, PV, K, step=0.25, face=None, _grid=False):
    """The crescent head made on the isopod's head piece, set by the preset:
      * face: eye size / place / height and the glabella from the preset (face_of), as the crescent's detail skin;
      * size: scaled across (x, y) so it stands to our first segment as it stood to the isopod's (first segment's
        half-width over the isopod piece 1's); its height set to HEAD_HEIGHT x the tallest thorax piece x headRelief;
      * its column's rear face on the joint; its middle-bottom then becomes the same isopod socket half as every other
        part's (the scaled one would not fit the ball): the old socket and fork are filled / cleared, paste_middle
        puts the socket half in;
      * the preset's eye solid (eyeSolid: the generator's eye, its lens lattice, stalk, brim), at full size (never
        squashed), on the crescent's eye; the occipital spine and head prongs where the preset has them.
    Returns the head (model mm) and its underside for the lip under it."""
    fc = face_of(P, face)
    head, info = head_piece(fc)                                             # work frame, isopod size
    # the head's height is set from its crown. A sculpted face (boss, tubercles, bullae ...) can stand above the crown,
    # and scaling by ITS top would squash the whole head under one bump: scale by the same face without the sculpt keys.
    sculpt = [k for k in fc if k not in BASE_FACE_KEYS and k not in ("suture_end", "suture_depth", "eye_ridge")]
    z_ref = head_piece({k: fc[k] for k in BASE_FACE_KEYS})[0].bounds[1][2] if sculpt else head.bounds[1][2]
    iso = _iso_load(); z0 = iso.bounds[0][2]; xc = 0.5 * (iso.bounds[0][0] + iso.bounds[1][0])
    iso.apply_translation((-xc, 0, -z0))
    pieces = sorted(iso.split(only_watertight=False), key=lambda p: p.bounds[0][1])
    loc, _, _ = pieces[0].ray.intersects_location([(8.0, 0.0, 3.0)], [(0, 1.0, 0)])
    y_rear = np.asarray(loc).reshape(-1, 3)[:, 1].max()                    # the head column's rear face, 8 mm off axis
    s = K["s"]; S1 = plans[1][2]
    w_seg = max(abs(S1["outline"](u, v)[0]) for u in np.linspace(-1, 1, 401) for v in (0.0, 0.5, 1.0)) / s
    f = w_seg / pieces[1].bounds[1][0]; fxy = f * s
    z_thorax = max(float(M.sample_grid(Sk["outline"], Sk["zfun"], 61, 31)[2].max()) for _, _, Sk, _ in (plans[1:-1] or plans[1:]))
    fz = HEAD_HEIGHT * z_thorax * float(P.get("headRelief", 1.0)) / z_ref
    yr = PV[0][0] + K["col_rear"]                                           # our head's rear face (model)
    ty = yr - fxy * y_rear
    head.apply_transform(np.diag([fxy, fxy, fz, 1.0])); head.apply_translation((0, ty, 0))
    # the dome's curve from the preset (headDomeExp, the generator's dome exponent; 1.5 = the approved head): heights
    # above the rim are remapped rim + (top - rim) t^(1.5 / exp), t = (z - rim) / (top - rim). A larger exponent fills
    # the dome out (flatter crown, steeper flanks), a smaller one peaks it. The rim and everything at rim level (the
    # horns) and the crown height are unchanged.
    g = 1.5 / float(P.get("headDomeExp", 1.5))
    if abs(g - 1.0) > 1e-3:
        V = head.vertices.copy(); top = z_ref * fz                         # the crown (a sculpted bump above it keeps going up)
        rim = HEAD_RIM * top
        t = np.clip((V[:, 2] - rim) / (top - rim), 0, None); up = V[:, 2] > rim
        V[up, 2] = rim + (top - rim) * t[up] ** g
        head = trimesh.Trimesh(V, head.faces, process=False)
    # rear middle: fill the old (scaled) socket, clear its fork behind the rear face; paste_middle does the rest
    w, L, Z = (v * s for v in HEAD_FILL)
    # the fill never rises above the head's own top (the head is lowered, the box is not)
    FX, FY = np.meshgrid(np.linspace(-w, w, 65), np.linspace(yr - L, yr, 41))
    o = np.c_[FX.ravel(), FY.ravel(), np.full(FX.size, 1e3)]
    locs, ri, _ = head.ray.intersects_location(o, np.tile((0, 0, -1.0), (len(o), 1)), multiple_hits=True)
    ht = np.full(len(o), 0.0); np.maximum.at(ht, ri, np.asarray(locs)[:, 2])
    fz_top = np.clip(np.minimum(ht.reshape(FX.shape), Z), 0.3, None)       # up to the head's own top, or Z
    fill = M._closed(np.c_[FX.ravel(), FY.ravel(), fz_top.ravel()], np.c_[FX.ravel(), FY.ravel(), np.zeros(FX.size)], FX.shape[0], FX.shape[1])
    H = M.to_manifold(head)
    H = H - M.to_manifold(M.box(2 * w, L + 60 * s, Z + 1, at=(0, yr - L, -1.0), align=("c", "min", "min")))   # up to Z
    H = _force(H + M.to_manifold(fill))
    head = max(M.from_manifold(H).split(only_watertight=False), key=lambda b: b.volume)
    # behind its rear face the head is a plate, as every other part is: the isopod head piece's cheek walls reach down
    # to the bed behind its column (they wrap the isopod's first piece), which is where our first segment's column
    # stands. Cut everything behind the rear face lower than WALL under the head's own top; the horns (thinner than
    # WALL at rim level) stay.
    step = _grid_step(step, head.bounds[1][0] - head.bounds[0][0] + 2 * step, head.bounds[1][1] - yr + step)
    X = np.arange(head.bounds[0][0] - step, head.bounds[1][0] + step, step); Y = np.arange(yr + 0.05, head.bounds[1][1] + step, step)
    GX, GY = np.meshgrid(X, Y); o = np.c_[GX.ravel(), GY.ravel(), np.full(GX.size, 1e3)]
    locs, ri, _ = head.ray.intersects_location(o, np.tile((0, 0, -1.0), (len(o), 1)), multiple_hits=True)
    locs = np.asarray(locs).reshape(-1, 3); ht = np.full(len(o), -np.inf)
    if len(locs): np.maximum.at(ht, ri, locs[:, 2])                       # no hits (a body narrower than the head's rear): nothing to cut
    ht = ht.reshape(GX.shape)
    cz = np.where(np.isfinite(ht), ht - WALL, -0.9)
    cut = M._closed(np.c_[GX.ravel(), GY.ravel(), np.maximum(cz, -0.9).ravel()], np.c_[GX.ravel(), GY.ravel(), np.full(GX.size, -1.0)], GX.shape[0], GX.shape[1])
    head = M.from_manifold(_force(M.to_manifold(head) - M.to_manifold(cut)))
    head = max(head.split(only_watertight=False), key=lambda b: b.volume)
    # the preset's ornaments on this head
    SC = HEAD.plan(P); extra = []; notes = []
    Lc = float(SC["Lc"]); margin = float(SC["margin"])
    if P.get("eyeSolid", 0) > 0.5 and P["eyeSize"] > 0.01:
        xe, ye, Re = info["eye"]; x, y, R = xe * fxy, ye * fxy + ty, Re * fxy
        EP = HEAD.eye_params(P, R); eye, n_lens = HEAD.eye_solid(**EP); notes.append(f"{n_lens} lenses/eye")
        zc = _surface_z(head, x, y, search=R)
        if zc is None: raise ValueError(f"eye at ({x:.1f}, {y:.1f}) is off the head")
        if EP["stalk"] > 0.05: z = zc - 0.3 + EP["stalk"]
        else:                                                               # sessile: base at the lowest point under it
            ring = [_surface_z(head, x + R * np.cos(a), y + R * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
            z = min([zc] + [r for r in ring if r is not None]) - 0.3
        e = eye.copy(); e.apply_translation((x, y, z)); extra += [e, M.mirror_x(e)]
    # the grafted spines, through the same function as the pin head (anatomy.head.spine_ornaments, 23 Oct 2026)
    yo = yr - 0.07 * Lc; zo = _surface_z(head, 0.0, yo, search=0.1 * Lc)
    zp = 0.6 * margin + 0.5
    loc, _, _ = head.ray.intersects_location([(0.0, head.bounds[0][1] - 5.0, zp)], [(0, 1.0, 0)])
    yf = float(np.asarray(loc).reshape(-1, 3)[:, 1].min()) if len(loc) else float(head.bounds[0][1])
    xg_ = 0.95 * float(head.bounds[1][0]); yg_ = yr - 2.0                       # the crescent head's genal corner
    zg = lambda x, y: (_surface_z(head, x, y, search=6.0) or 1.0)
    for nm, solids, how in HEAD.spine_ornaments(P, Lc=Lc, margin=margin, wh=xg_, y_front=yf, y_rear=yr,
                                                z_occ=(zo if zo is not None else 1.0) - 1.0, z_genal=zg, yr_genal=yg_, z_front=zp):
        extra += solids
    if extra: head = M.union(head, *extra)
    head.metadata["notes"] = notes
    # underside behind the rear face: lowest head surface over each point (+inf where the head is not overhead)
    step = _grid_step(step, 2 * head.bounds[1][0] + 2 * step, head.bounds[1][1] - yr + 0.5 + step)
    X = np.arange(-head.bounds[1][0] - step, head.bounds[1][0] + step, step); Y = np.arange(yr - 0.5, head.bounds[1][1] + step, step)
    GX, GY = np.meshgrid(X, Y); o = np.c_[GX.ravel(), GY.ravel(), np.full(GX.size, -1.0)]
    locs, ri, _ = head.ray.intersects_location(o, np.tile((0, 0, 1.0), (len(o), 1)), multiple_hits=True)
    locs = np.asarray(locs).reshape(-1, 3); hb = np.full(len(o), np.inf)
    if len(locs): np.minimum.at(hb, ri, locs[:, 2])
    hb = hb.reshape(GX.shape)
    U = _underside_fn(float(X[0]), float(Y[0]), float(step), hb)
    return (head, U, (float(X[0]), float(Y[0]), float(step), hb)) if _grid else (head, U)


SKIPPED = []


def _tops(mesh, xs, ys):
    """Top surface heights at many (x, y) at once (nan where the ray misses the mesh)."""
    xs, ys = np.atleast_1d(xs).astype(float), np.atleast_1d(ys).astype(float)
    org = np.c_[xs, ys, np.full(len(xs), 1e3)]; dirs = np.tile([0.0, 0.0, -1.0], (len(xs), 1))
    loc, idx, _ = mesh.ray.intersects_location(org, dirs)
    out = np.full(len(xs), np.nan)
    for p_, i in zip(np.asarray(loc).reshape(-1, 3), np.asarray(idx).ravel()):
        if not (out[i] >= p_[2]): out[i] = p_[2]
    return out


def free_spine_root(sd, mesh, P, zone=None):
    """Where a free spine stands on the built `mesh` (24 Oct 2026): its root moved onto the plate where the collar's
    footprint would hang over a joint, a pleural notch or the margin (rows.snap_root, the same rule the studio draws
    with), and the root height: below the LOWEST plate top under the collar (so the whole collar is buried on a sloping
    pleura), yet no deeper than 1.5 mm under the top at the root (the plate over a lip is WALL = 2 mm thick).
    Returns (x, y, top, lowest top under the collar, highest underside under it, cover, thickness factor) or None when
    nothing is under it within reach."""
    import rows as RW
    x, y = float(sd["x"]), float(sd["y"]); rc = RW.FREE_COLLAR * RW.free_root_radius(P)
    zone = zone or (lambda xs, ys: np.ones(np.shape(xs), bool))
    on_plate = RW.one_surface(lambda xs, ys: _tops(mesh, xs, ys), zone)
    if not np.isfinite(_tops(mesh, [x], [y])[0]) and _surface_z(mesh, x, y, search=2.0) is None: return None
    x1, y1, cov, fac = RW.fit_free_root(on_plate, x, y, RW.free_root_radius(P), axis=abs(x) < 0.75)
    rc *= fac; ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    xs, ys = np.r_[x1, x1 + rc * np.cos(ang)], np.r_[y1, y1 + rc * np.sin(ang)]
    tops = _tops(mesh, xs, ys)
    if not np.isfinite(tops[0]): return None
    under = []                                                               # the plate's underside over the collar's footprint (0 = solid to the bed)
    for px, py in zip(xs, ys):
        hits = mesh.ray.intersects_location([(px, py, -1e3)], [(0.0, 0.0, 1.0)])[0]
        under.append(float(np.asarray(hits).reshape(-1, 3)[:, 2].min()) if len(hits) else 0.0)
    return x1, y1, float(tops[0]), float(np.nanmin(tops)), float(max(under)), cov, fac


def _spine_clear(h, plate, others):
    """Does a free spine solid stay out of what it must not enter: the hollow under its own plate (its vertices outside
    the plate yet below the plate's top where the plate exists -- the belly of the tube through a 2 mm lip plate into
    the joint) and every other part at rest? Returns (ok, why)."""
    V = h.vertices
    out = ~np.concatenate([plate.contains(V[i:i + 128]) for i in range(0, len(V), 128)])   # in batches: one ray query over a
                                                                                             # long hooked tube ran to 6 GB
    if out.any():
        tops = _tops(plate, V[out, 0], V[out, 1]); low = V[out][np.isfinite(tops) & (V[out, 2] < tops - 0.05)]
        if len(low):
            under = np.array([_underside(plate, p_[0], p_[1]) for p_ in low]); hol = (under > 0.1) & (low[:, 2] < under - 0.1)
            if hol.any(): return False, f"{int(hol.sum())} points under its plate, {float(np.max(under[hol] - low[hol, 2])):.1f} mm"
            if (low[:, 2] < -0.1).any(): return False, "below the bed"
    lo, hi = h.bounds
    for name, m in others:
        b0, b1 = m.bounds
        if (hi < b0).any() or (lo > b1).any(): continue
        inter = M.intersection(h, m); v = M.volume(inter) if len(inter.faces) else 0.0
        if v > 0.5: return False, f"into {name} by {v:.0f} mm3"
    return True, ""


def free_spine_solid(sd, mesh, P, others=(), zone=None):
    """One free spine (and its mirror unless on the axis) as solids standing on `mesh` at the spine's (x, y): a curved
    tube (anatomy.common.curved_spine) with a collar, its root placed and sunk by free_spine_root, leaving at
    rows.free_spine_angles. The tube must not pass through its own plate into the joint below nor into another part
    (`others`: [(name, mesh)]): if it does, it leaves steeper (+15, +30, +45 degrees) and then thinner (x0.7, x0.5) until
    it is clear; what was changed is noted in ROWS_INFO['free_notes']. [] if nothing is under it."""
    import rows as RW
    L = float(sd["len"])
    if L < 0.5: return []
    rt = free_spine_root(sd, mesh, P, zone)
    if rt is None: return []
    x, y, top, low, z_under, cov, fit = rt
    r0 = RW.free_root_radius(P); pitch0, bend0 = RW.free_spine_angles(sd.get("rise", 45.0)); rise = pitch0 + bend0 + float(sd.get("bend", 0.0))   # bend: extra turn
    tines = int(sd.get("tines", 1) or 1)
    def make(rb, rt_, zr, pitch):                                            # a plain curved spine, or a prong (25 Oct 2026): a shared stem that
        if tines <= 1:                                                       # splits into `tines` tines fanned by `splay`, lifted by `curl` at the split
            return curved_spine(rb, rt_, L, (x, y, zr), yaw_deg=float(sd.get("yaw", 0.0)), pitch_deg=pitch, bend_deg=rise - pitch, roll_deg=float(sd.get("roll", 0.0)), flare=1.4,
                                hook=float(sd.get("hook", 0.0)), turn_at=float(sd.get("turn_at", -1.0)))
        return prong(tines, L, float(sd.get("splay", 40.0)), rb, rt_, (x, y, zr), yaw_deg=float(sd.get("yaw", 0.0)), pitch_deg=pitch, root_r=rb,
                     stem_frac=float(sd.get("stem", 0.4)), curl_deg=float(sd.get("curl", 0.0)), bend_deg=rise - pitch, roll_deg=float(sd.get("roll", 0.0)))
    tried = None
    if fit < 1.0 or cov < 1.0: ROWS_INFO.setdefault("free_notes", []).append(f"spine at ({x:.0f},{y:.0f}): " + (f"{fit:.2f}x as thick, to fit the plate" if fit < 1.0 else "") + ("" if cov >= 1.0 else f"; collar {cov*100:.0f}% on the plate (no room nearby)"))
    for dp, fac in [(dp, fit * f) for f in (1.0, 0.7, 0.5) for dp in (0, 15, 30, 45)]:
        rc = RW.FREE_COLLAR * r0 * fac; pitch = pitch0 + dp
        dip = rc * abs(np.cos(np.radians(pitch))) if tines <= 1 else r0 * fac   # (a prong's root is a sphere of its base radius)
        zr = max(low - 0.3, z_under + 0.3 + dip)                                   # the whole collar buried (below the lowest top under it, on a sloping
        if zr > top - 0.3: continue                                                # pleura), yet the root ring -- perpendicular to the leave, so it dips
                                                                                   # rc cos(pitch) -- above the plate's underside; a ring that would stand
                                                                                   # proud of the top cannot sit in this plate at this thickness
        h = make(r0 * fac, 0.45 * min(1.0, fac + 0.3), zr, pitch)
        ok, why = _spine_clear(h, mesh, others)
        if tried is None: tried = why
        if ok:
            if dp or fac < fit - 1e-9:
                ROWS_INFO.setdefault("free_notes", []).append(f"spine at ({x:.0f},{y:.0f}): leaves {dp:.0f} degrees steeper" + (f", {fac:.2f}x as thick" if fac < fit - 1e-9 else "") + (f" (as drawn it went {tried})" if tried else " (as drawn, its root ring would have cut the plate's underside)"))
            return [h] if abs(x) < 0.75 else [h, M.mirror_x(h)]
    ROWS_INFO.setdefault("free_notes", []).append(f"spine at ({x:.0f},{y:.0f}): could not be kept clear ({tried or 'no thickness sits in this plate'}); built thinnest and steepest, root at the top")
    fac = 0.5 * fit; h = make(r0 * fac, 0.45 * min(1.0, fac + 0.3), top - 0.3, pitch0 + 45)
    return [h] if abs(x) < 0.75 else [h, M.mirror_x(h)]




def body_ornaments(P, plans, parts, skip=()):
    """The preset's spines on the body, as the generator puts them: each thorax ring's axial spine, the tail's
    terminal spine and prongs (plan frame, moved to the part's rest placement). An axial spine stands where the ring's
    top is open to the sky: where the generator's spot lies under the plate of the part ahead (the lip), it moves back
    along the axis to the first open point and stands on the part's actual top there."""
    for k, (name, mod, S, off) in enumerate(plans):
        if name == "head" or k in skip: continue
        solids = []; before = parts[k]
        for entry in mod.ornaments(P, S):
            nm, ss, how = (entry if len(entry) == 3 else (entry[0], [entry[1]], "union"))
            for x in ss:
                x = x.copy(); x.apply_translation((0, off, 0))
                if nm == "axialSpine":
                    y0 = off + S["ovl"] + 0.45 * (S["d"] - S["ovl"]); z0 = S["h"] + S["rise"] - 1.0
                    placed = False
                    for y in np.arange(y0, off + S["d"] + 4.0, 0.1):
                        mine = _surface_z(parts[k], 0.0, y)
                        if mine is None: continue
                        # covered = the part ahead's plate lies right over this point (within 3 mm)
                        loc, _, _ = parts[k - 1].ray.intersects_location([(0.0, y, mine + 0.05)], [(0, 0, 1.0)])
                        loc = np.asarray(loc).reshape(-1, 3)
                        if not len(loc) or loc[:, 2].min() - mine > 3.0:
                            x.apply_translation((0, y - y0, mine - 1.0 - z0)); placed = True; break
                    if not placed:                                          # the whole ring is under the plate ahead
                        SKIPPED.append(f"{name}: axial spine (ring covered by the part ahead)"); continue
                solids.append(x); LAST_ORNAMENTS.append(dict(part=k, name=nm, solid=x, before=before))
        if solids: parts[k] = M.union(parts[k], *solids)
    margin_spine_solids(plans, parts, skip)                                  # the shield's margin spines (2 Nov 2026)
    # the free spines (24 Oct 2026): each stands on the part whose plate is under its (x, y) -- found on the built parts
    free = ROWS_INFO.get("free_spines") or []
    if free:
        y_first = plans[1][3]
        for sd in free:
            x, y = float(sd["x"]), float(sd["y"])
            if y < y_first: continue                                       # on the head: _build adds those
            best = None
            for k in range(1, len(plans)):
                if k in skip: continue
                z = _surface_z(parts[k], x, y)
                if z is not None and (best is None or z > best[1]): best = (k, z)   # the topmost plate owns the point
            import rows as RW
            rc = RW.FREE_COLLAR * RW.free_root_radius(P)
            if best is None or not RW.free_zone(plans, best[0])(x, y)[0]:  # over a joint, a notch, a lip or a rear plate: the part whose open top covers most of the collar
                cand = None
                for k in range(1, len(plans)):
                    if k in skip: continue
                    zone = RW.free_zone(plans, k)
                    c = RW.footprint_cover(lambda xs, ys, cx, cy, m=parts[k], zn=zone: np.isfinite(_tops(m, xs, ys)) & zn(xs, ys), x, y, rc)
                    if c > 0 and (cand is None or c > cand[1]): cand = (k, c)
                best = cand or best
            if best is None: continue
            others = [(plans[j][0], parts[j]) for j in range(1, len(plans)) if j != best[0] and j not in skip]
            import rows as RW
            sols = free_spine_solid(sd, parts[best[0]], P, others, zone=RW.free_zone(plans, best[0]))
            for h in sols: LAST_ORNAMENTS.append(dict(part=best[0], name="free spine", solid=h, before=parts[best[0]]))
            if sols: parts[best[0]] = M.union(parts[best[0]], *sols)
    if ROWS_INFO.get("domes"):                                               # 9 Nov 2026: the domes on the body (the head's go on in _build)
        import rows as _RW
        dome_solids_on([d for d in _RW.dome_instances(ROWS_INFO["domes"]) if float(d["y"]) >= plans[1][3]], parts, plans, skip=skip)
    if ROWS_INFO.get("textures"):                                            # 9 Nov 2026: the spike textures on the body (the head's go on in _build)
        import rows as _RW
        rest = ROWS_INFO.get("tex_body")
        if rest is None: rest = [s for s in _RW.texture_spikes(ROWS_INFO["textures"]) if s["y"] >= plans[1][3]]
        textures_on(rest, parts, plans, skip=skip)
    if ROWS_INFO.get("grooves"):                                             # 9 Nov 2026: the grooves on the body (the head's are carved in _build)
        rest = ROWS_INFO.get("groove_body")
        grooves_on(ROWS_INFO["grooves"] if rest is None else rest, parts, skip=skip)


def margin_spine_solids(plans, parts, skip=()):
    """The shield's margin spines (rows.shield_rows, 2 Nov 2026): each on its own row's part, rooted just inside the
    pleura's end at the plate's mid-height so it is the plate continuing, leaving at its yaw (0 back, 90 out) and rise,
    bending by `bend` toward the rear (in the horizontal plane), hooked by `hook`. Unioned onto the part, both sides."""
    from anatomy import organic as OR
    for sd in ROWS_INFO.get("margin_spines") or []:
        k = 1 + int(sd["row"])
        if k >= len(plans) or k in skip or plans[k][0] == "head": continue
        name, mod, S, off = plans[k]
        w = float(S.get("X_tip", S["w"])); r = float(sd["w"])
        yf, yr_ = (float(v[0]) for v in S["edges"](np.array([0.995 * w]))); yc = 0.5 * (yf + yr_)
        xr = w - 1.6 * r; zt = _surface_z(parts[k], xr, yc + off)
        if zt is None: zt = float(S["zfun"](np.array([xr]), np.array([yc]))[0])
        yaw = float(sd["yaw"]); pitch = float(sd["rise"]); at = (xr, yc + off, 0.5 * zt)
        roll = OR.curve_roll(yaw, pitch, at, toward=(0.0, 1.0, 0.0))
        h = curved_spine(r, 0.4 * r, float(sd["len"]) + 1.6 * r, at, yaw_deg=yaw, pitch_deg=pitch, bend_deg=float(sd["bend"]), roll_deg=roll,
                         plate=max(zt, 0.8), hook=float(sd.get("hook", 0.0)))
        for x in (h, M.mirror_x(h)): LAST_ORNAMENTS.append(dict(part=k, name="margin spine", solid=x, before=parts[k]))
        parts[k] = M.union(parts[k], h, M.mirror_x(h))


def dome_solid(d, mesh, max_out=None):
    """One dome (rows.dome_instances, 9 Nov 2026) standing on `mesh`: a superellipsoid, half-width w across and half-length
    l along (turned by `turn` in plan), its top h above the surface at its centre, its profile `shape` (2 round, below 2
    pointed, above 2 flat-topped). Its base reaches 1 mm below the LOWEST surface under its footprint, so it is seated
    all round on a sloping or curved plate, and it is cut at the bed, so a dome that overhangs the margin (Terataspis'
    frontal lobe) is a dome standing on the bed, never a ball under it. None when nothing is under it."""
    x, y, w, l, h = float(d["x"]), float(d["y"]), float(d["w"]), float(d["l"]), float(d["h"])
    p = float(d["shape"]); t = np.radians(float(d["turn"])); c, s_ = np.cos(t), np.sin(t)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False); rr = np.r_[0.0, 0.5, 1.0]
    fx = np.concatenate([[0.0]] + [r * np.cos(ang) for r in rr[1:]]); fy = np.concatenate([[0.0]] + [r * np.sin(ang) for r in rr[1:]])
    px = x + c * fx * w - s_ * fy * l; py = y + s_ * fx * w + c * fy * l
    tops = _tops(mesh, px, py)
    if not np.isfinite(tops).any(): return None
    zc = float(tops[0]) if np.isfinite(tops[0]) else float(np.nanmax(tops))
    zlow = float(np.nanmin(tops)); depth = max(zc - zlow, 0.0) + 1.0
    U = trimesh.creation.icosphere(subdivisions=4, radius=1.0); V = U.vertices.copy()
    rho = np.hypot(V[:, 0], V[:, 1]); vz = V[:, 2]
    e = 2.0 / p
    rho2 = np.power(np.clip(rho, 0, 1), e); z2 = np.sign(vz) * np.power(np.abs(vz), e)
    k_ = np.where(rho > 1e-9, rho2 / np.maximum(rho, 1e-9), 0.0)
    X = V[:, 0] * k_ * w; Y = V[:, 1] * k_ * l; Z = np.where(z2 > 0, z2 * h, z2 * depth)
    V2 = np.c_[x + c * X - s_ * Y, y + s_ * X + c * Y, zc + Z]
    dome = trimesh.Trimesh(V2, U.faces, process=True)
    if not dome.is_volume: dome.fix_normals()
    top_z = zc + h + 2.0                                                    # 9 Nov 2026: the box reaches above the dome's top (it was sized by
    bed = trimesh.creation.box(extents=(4 * (w + l) + 4, 4 * (w + l) + 4, 2 * top_z)); bed.apply_translation((x, y, top_z))   # h + depth alone, so a
    out = M.from_manifold(M.to_manifold(dome) ^ M.to_manifold(bed))         # small dome high on a plate fell above it and came back empty)
    return out if len(out.faces) else None


def spike_texture_solids(spikes, mesh):
    """The spike texture's spikes standing on `mesh` (9 Nov 2026): each a tapered, optionally curved spine
    (anatomy.common.curved_spine) rooted 0.8 r under the surface at (x, y), leaving along (yaw, rise). Spikes with no
    surface under them (off the part) are skipped. One list of solids (for one union)."""
    if not spikes: return []
    X = np.array([s["x"] for s in spikes]); Y = np.array([s["y"] for s in spikes]); Z = _tops(mesh, X, Y); out = []
    for s, z in zip(spikes, Z):
        if not np.isfinite(z) or z < 0.5: continue
        r = float(s["r"]); out.append(curved_spine(r, max(0.05, float(s["tip"]) * r), float(s["len"]) + 0.8 * r, (float(s["x"]), float(s["y"]), float(z) - 0.8 * r),
                                                   yaw_deg=float(s["yaw"]), pitch_deg=float(s["rise"]), bend_deg=float(s["bend"]), plate=float(z)))
    return out


def textures_on(spikes, parts, plans, H=None, skip=()):
    """The spike textures onto the animal: spikes ahead of the first row onto the head (returned for H), the rest onto
    the topmost piece at each spike (one union per piece). Spikes that land on nothing are counted in LAST_AUDIT."""
    if H is not None:                                                       # onto the head alone
        out_H = spike_texture_solids(spikes, H); n = len(spikes) - len(out_H)
        if n: LAST_AUDIT.append(f"spike texture: {n} spike{'s' if n > 1 else ''} off the head, not built")
        return out_H
    body_s = spikes; out_H = []; lost = 0; by = {}
    for s in body_s:
        best = None
        for k in range(1, len(plans)):
            if k in skip: continue
            z = _surface_z(parts[k], float(s["x"]), float(s["y"]))
            if z is not None and (best is None or z > best[1]): best = (k, z)
        if best is None: lost += 1; continue
        by.setdefault(best[0], []).append(s)
    for k, ss in by.items():
        sol = spike_texture_solids(ss, parts[k]); lost += len(ss) - len(sol)
        if sol: parts[k] = M.union(parts[k], *sol)
    if lost: LAST_AUDIT.append(f"spike texture: {lost} spike{'s' if lost > 1 else ''} off the animal, not built")
    return out_H


def groove_solid(g, mesh_list):
    """One groove (9 Nov 2026) as the solid to carve: a round-bottomed channel of half-width w following the path (x, y),
    its floor d below the surface -- the top of whichever mesh in `mesh_list` is highest at each sample. Spheres every
    0.5 w along the path, each consecutive pair hulled into a capsule; mirrored unless the path lies on the axis. None
    if no point of it is over the animal."""
    from manifold3d import Manifold
    P = np.asarray(g["pts"], float); w, d = float(g["w"]), float(g["d"])
    seg = np.hypot(*np.diff(P, axis=0).T); s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 1e-6: return None
    n = max(2, int(np.ceil(s[-1] / (0.5 * w))) + 1); t = np.linspace(0, s[-1], n)
    X = np.interp(t, s, P[:, 0]); Y = np.interp(t, s, P[:, 1])
    Z = np.full(n, -np.inf)
    for m in mesh_list:
        z = _tops(m, X, Y); Z = np.where(np.isfinite(z) & (z > Z), z, Z)
    ok = np.isfinite(Z) & (Z > d + 0.2)                                    # never through a plate thinner than the groove
    if not ok.any(): return None
    caps = []; prev = None
    for i in range(n):
        if not ok[i]: prev = None; continue
        sph = Manifold.sphere(w, 16).translate((float(X[i]), float(Y[i]), float(Z[i] - d + w)))
        if prev is not None: caps.append(Manifold.batch_hull([prev, sph]))
        else: caps.append(sph)
        prev = sph
    tool = Manifold.batch_boolean(caps, __import__("manifold3d").OpType.Add) if len(caps) > 1 else caps[0]
    if (np.abs(P[:, 0]) >= 0.75).any(): tool = tool + tool.mirror((1.0, 0.0, 0.0))
    return M.from_manifold(tool)


def grooves_on(grooves, parts, H=None, skip=()):
    """Carve every groove from the head (H, when given) or the body parts whose plan it crosses. Returns the new H."""
    for g in grooves or []:
        if H is not None:
            tool = groove_solid(g, [H])
            if tool is not None: H = M.difference(H, tool)
            continue
        idx = [k for k in range(1, len(parts)) if k not in skip]
        tool = groove_solid(g, [parts[k] for k in idx])
        if tool is None: continue
        lo, hi = tool.bounds
        for k in idx:
            b0, b1 = parts[k].bounds
            if (hi < b0).any() or (lo > b1).any(): continue
            parts[k] = M.difference(parts[k], tool)
    return H


def dome_solids_on(domes, parts, plans, H=None, skip=()):
    """Each dome onto the piece whose plate is under it: the head (built H, or parts[0]) ahead of the first row, else the
    topmost plate at its centre -- or, where its centre overhangs a margin, the piece most of its footprint stands on."""
    y_first = plans[1][3]; out_H = []
    for d in domes:
        if float(d["y"]) < y_first:
            target = H if H is not None else parts[0]
            sol = dome_solid(d, target)
            if sol is not None: out_H.append(sol)
            else: LAST_AUDIT.append(f"dome at ({d['x']:.1f}, {d['y']:.1f}) mm: off the head, not built")
            continue
        best = None
        for k in range(1, len(plans)):
            if k in skip: continue
            z = _surface_z(parts[k], float(d["x"]), float(d["y"]))
            if z is not None and (best is None or z > best[1]): best = (k, z)
        if best is None:
            LAST_AUDIT.append(f"dome at ({d['x']:.1f}, {d['y']:.1f}) mm: off the animal, not built"); continue
        sol = dome_solid(d, parts[best[0]])
        if sol is not None:
            LAST_ORNAMENTS.append(dict(part=best[0], name="dome", solid=sol, before=parts[best[0]]))
            parts[best[0]] = M.union(parts[best[0]], sol)
    return out_H


def _SH_RELIEF(sh):
    import importlib; return importlib.import_module(type(sh).__module__).HC.RELIEF
def _SH_RIM(sh, face):
    import importlib; HC_ = importlib.import_module(type(sh).__module__).HC; return HC_.face_of(face).get("rim", HC_.RIM)


GENAL_EPS = 0.02    # outline genal_one: how far the spine's strip stands over the plate inside the head, scale-1 units


def genal_piece_solids(S, off, face):
    """The shaped head's genal piece (anatomy/genal.py through shaped_head.Shape.piece) as solids, both sides, in model mm,
    solid to the bed. Where the body passes under it, pocket_head hollows it (12 Nov 2026: nothing is lifted, nudged or
    trimmed any more). A plain head's spine is ONE strip along its own centreline, starting a little inside the head --
    where the plate carries the same ridge (Shape.spine_field), so the two are one surface -- and ending in a cap closed
    to a point (round, or drawn out with genal_sharp). A brimmed head (harpetid) keeps its bands."""
    sh = S["shape"]; pc = getattr(sh, "piece", None)
    if pc is None or not pc.bands: return []
    k = S["scale"]; kz = S["kz"]; flap = S["flap"]; out = []
    strip = not sh.o["brim_w"] > 0; one = bool(getattr(sh, "clear_root", False))   # outline genal_one, on a head whose spine is its genal angle (shaped_head)
    if strip:
        sk = np.asarray(pc.skeleton, float); cum = np.r_[0, np.cumsum(np.hypot(*np.diff(sk, axis=0).T))]
        Ls_ = min(float(pc.Ls), float(cum[-1])); gs = float(sh.o.get("genal_sharp", 0.0)); hw_end = float(pc.hw(Ls_))
        lp = sh.lead_path() if one else None; la = None if lp is None else np.r_[0, np.cumsum(np.hypot(*np.diff(lp, axis=0).T))]
        lead = float(la[-1]) if one else 0.8 * pc.W; capL = (1.5 + 2.5 * gs) * hw_end; n_lead = 72 if one else 12
        t0 = (sk[1] - sk[0]) / max(np.hypot(*(sk[1] - sk[0])), 1e-12); i1 = np.searchsorted(cum, Ls_ - 1e-9); i1 = min(max(i1, 1), len(sk) - 1)
        t1 = (sk[i1] - sk[i1 - 1]) / max(np.hypot(*(sk[i1] - sk[i1 - 1])), 1e-12); end = np.array([np.interp(Ls_, cum, sk[:, 0]), np.interp(Ls_, cum, sk[:, 1])])
        nu_b, nv_b = (201, 33) if one else (141, 17)
        S_ = np.r_[np.linspace(-lead, 0, n_lead, endpoint=False), np.linspace(0, Ls_, nu_b - n_lead - 24, endpoint=False), Ls_ + capL * np.linspace(0, 1, 24)]
        cx = np.where(S_ < 0, sk[0, 0] + S_ * t0[0], np.where(S_ > Ls_, end[0] + (S_ - Ls_) * t1[0], np.interp(S_, cum, sk[:, 0])))
        cy = np.where(S_ < 0, sk[0, 1] + S_ * t0[1], np.where(S_ > Ls_, end[1] + (S_ - Ls_) * t1[1], np.interp(S_, cum, sk[:, 1])))
        if one:                                                       # inside the head the centreline is the head's own (Shape.lead_path)
            cx = np.where(S_ < 0, np.interp(S_ + lead, la, lp[:, 0]), cx); cy = np.where(S_ < 0, np.interp(S_ + lead, la, lp[:, 1]), cy)
        tx, ty = np.gradient(cx), np.gradient(cy); tn = np.maximum(np.hypot(tx, ty), 1e-12); nx, ny = ty / tn, -tx / tn
        tc = np.clip((S_ - Ls_) / max(capL, 1e-9), 0, 1); close = (1 - gs) * np.sqrt(np.clip(1 - tc ** 2, 0, 1)) + gs * (1 - tc)
        hw_ = np.array([float(pc.hw(min(max(s_, 0.0), Ls_))) for s_ in S_]) * close
        hw_[-1] = 0.0                                                       # the apex: one point exactly (a 1e-9 ring is not watertight)
        sn = np.clip(S_ / max(Ls_ + capL, 1e-9), 0, 1)
        crest = sh.o["horn_h"] * _SH_RELIEF(sh) * (1 - (0.55 + 0.42 * gs) * sn)
        crest = np.minimum(crest, float(sh.o.get("horn_aspect", 1.0)) * 2.0 * hw_ / max(getattr(sh, "zk", 1.0), 1e-6))
        flat = one and float(sh.o.get("genal_flat", 0.0)) > 0
        if flat:                                                            # genal_flat: everything level. The plate fills the corner, the spine is a
            crest = np.minimum(sh.level(face), float(sh.o.get("horn_aspect", 1.0)) * 2.0 * hw_ / max(getattr(sh, "zk", 1.0), 1e-6))   # flat
            crest = crest * (S_ >= -0.5 * pc.W)                             # blade at that height (it starts inside the fill, at the fill's height: nothing to see)
        elif one: crest = crest * (1 - smoothstep(0.0, lead, -S_))          # genal_one: the ridge fades forward on the head, as the head's own does (Shape.spine_field)
        e_ = 0.6 * float(_SH_RIM(sh, face)) * close
        V_ = np.linspace(-1, 1, nv_b)[:, None]; tt = 1 - np.abs(V_)
        sect = (1 - gs) * np.sqrt(np.clip(1 - (1 - tt) ** 2, 0, 1)) + gs * tt ** 0.75
        if flat: sect = np.sqrt(np.clip(1 - (1 - np.clip(tt / 0.35, 0, 1)) ** 2, 0, 1))   # a flat top between two rounded shoulders
        hw_s = np.repeat(hw_[None, :], nv_b, 0)                             # the half-width on each side of the centreline
        if one:
            from scipy.ndimage import gaussian_filter1d
            RO_ = float(sh.ax[-1])
            def in_head(x, y):
                yf_, yr_ = sh.edges(np.abs(x)); return (np.abs(x) <= RO_) & (y >= yf_) & (y <= yr_)
            fr = np.linspace(1.0, 0.05, 115); ld = S_ < 0
            for sgn in (1.0, -1.0):                                         # inside the head each side stops just short of the head's margin, and the
                px = cx[None, ld] + sgn * fr[:, None] * hw_[None, ld] * nx[None, ld]; py = cy[None, ld] + sgn * fr[:, None] * hw_[None, ld] * ny[None, ld]   # section is
                ok = in_head(px, py); first = np.where(ok.any(0), ok.argmax(0), len(fr) - 1)                           # fitted to that width, so its edge lies ON the plate
                over = 0.995 if flat else 0.97 + 0.05 * smoothstep(-pc.W, 0.0, S_[ld])   # ... but for the last root width (not genal_flat), where it comes out to the margin and a hair
                keep = np.where(first > 0, np.minimum(over * fr[first], 1.0), 1.0)   # past it: there the plate is at its edge floor and the strip's own edge
                keep = np.minimum(gaussian_filter1d(keep, 2.0, mode="nearest"), keep + 0.005)   # is the head's, so it runs on into the spine's edge unbroken
                rows = np.nonzero((V_[:, 0] * sgn) > 0)[0]; cols = np.nonzero(ld)[0]
                hw_s[np.ix_(rows, cols)] = hw_[None, cols] * keep[None, :]
        x1 = cx[None, :] + V_ * hw_s * nx[None, :]; y1 = cy[None, :] + V_ * hw_s * ny[None, :]
        z1 = e_[None, :] + crest[None, :] * sect
        if one:                                                       # at the root the strip carries the whole surface: its ridge run into the
            inside = in_head(x1, y1); e0 = 0.6 * float(_SH_RIM(sh, face))   # plate's surface under it (inside the head) or into the edge floor (outside)
            soft = smoothstep(0.0, lead, -S_)[None, :] * (V_ < 0)           # -- one formula across the margin, so nothing steps where the strip leaves.
            G1 = crest[None, :] * ((1 - soft) * sect + soft * np.sin(0.5 * np.pi * tt) ** 2)   # Forward its inner side softens (no edge): the border swells into it
            zpl = np.where(inside, sh.z(x1, y1, face, ridge=False), e0)
            S_in = float(S_[inside.any(0)].max()) if inside.any() else 0.0  # it eases to its own section over one root width past the head's last column
            wb = 1 - smoothstep(S_in, S_in + pc.W, S_)[None, :]
            if flat: G1 = crest[None, :] * (wb + (1 - wb) * sect)          # genal_flat: flat right to its edges while it is over the head (walls), then shouldered
            zf = np.maximum(zpl, e0 + G1) if flat else np.maximum(sh.ridge_on(zpl, G1, e0, s=0.1), e0 + G1)
            z1 = (1 - wb) * z1 + wb * zf + GENAL_EPS                        # a hair above the plate (which is built without the ridge)
        X = k * x1; Y = flap + k * y1 + off; top = np.maximum(kz * z1, 0.6); top[:, -1] = top[:, -1].mean()
        m_ = M._closed(np.c_[X.ravel(), Y.ravel(), top.ravel()], np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)], nv_b, nu_b)
        if m_.volume < 0: m_.invert()
        out += [m_, M.mirror_x(m_)]
    for nm, o_, s_of in pc.bands:
        if strip and nm != "web": continue                                  # the strip replaces every band but the web
        nu_b = 31 if nm == "root" else 81; nv_b = 13
        U_ = np.linspace(-1, 1, nu_b); V_ = np.linspace(0, 1, nv_b)
        P1 = np.array([[o_(u_, v_) for u_ in U_] for v_ in V_]); x1, y1 = P1[..., 0], P1[..., 1]
        sg = np.repeat(np.array([s_of(u_) for u_ in U_])[None, :], nv_b, 0); vg = np.repeat(V_[:, None], nu_b, 1)
        X = k * x1; Y = flap + k * y1 + off; top = np.maximum(kz * sh.piece_z(nm, sg, vg, x1, y1, face), 0.6)
        for i in (0, nu_b - 1):                                             # a pinched end (a round tip's apex) carries one z
            if np.ptp(x1[:, i]) < 1e-9 and np.ptp(y1[:, i]) < 1e-9: top[:, i] = top[:, i].mean()
        m_ = M._closed(np.c_[X.ravel(), Y.ravel(), top.ravel()], np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)], nv_b, nu_b)
        out += [m_, M.mirror_x(m_)]
    return out


def margin_fringe(sh, S, k, off, Lc):
    """The studio head's margin fringe (outline fringe_n, 2 Nov 2026): fringe_n small spines a side, spaced along the
    front-and-side margin from fringe_from to fringe_to (0 the axis .. 1 the genal angle), each leaving the margin outward
    (square to it), rooted just inside the plate's edge at mid-height so it is the plate continuing, lifting by
    fringe_rise. [] when fringe_n is 0."""
    import shaped_head as SH
    o = sh.o; n = int(o.get("fringe_n", 0) or 0)
    if n <= 0: return []
    ax = np.linspace(0.0, float(sh.xg), 400); yf = np.asarray(sh.edges(ax)[0], float); ok = np.isfinite(yf)
    X = k * ax[ok]; Y = S["flap"] + k * yf[ok] + off
    sarc = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(Y)))]
    if sarc[-1] < 1e-6: return []
    r0 = float(o.get("fringe_w", 0.035)) * k * SH.RO; L = float(o.get("fringe_len", 0.25)) * Lc; out = []
    for t in np.linspace(float(o.get("fringe_from", 0.35)), float(o.get("fringe_to", 0.9)), n):
        st = t * sarc[-1]; px, py = np.interp(st, sarc, X), np.interp(st, sarc, Y)
        tx, ty = np.interp(st + 0.5, sarc, X) - np.interp(st - 0.5, sarc, X), np.interp(st + 0.5, sarc, Y) - np.interp(st - 0.5, sarc, Y)
        nn = max(np.hypot(tx, ty), 1e-9); nx, ny = ty / nn, -tx / nn                  # outward: away from the head (its inside is behind the edge)
        if ny > 0: nx, ny = -nx, -ny
        rx, ry = px - 1.6 * r0 * nx, py - 1.6 * r0 * ny
        zr = float(S["zfun"](np.array([abs(rx)]), np.array([ry - off]))[0])
        sp = curved_spine(r0, 0.4 * r0, L + 1.6 * r0, (rx, ry, 0.5 * zr), yaw_deg=float(np.degrees(np.arctan2(nx, ny))),
                          pitch_deg=float(o.get("fringe_rise", 8.0)), plate=max(zr, 0.8))
        out += [sp, M.mirror_x(sp)]
    return out


def shaped_head(P, plans, PV, K, J, outline, face):
    """The head drawn whole on a parametric outline (shaped_head.py), as a height-field solid like every other part,
    solid to the bed with its genal piece; where the body passes under it, pocket_head (in _build) hollows its underside."""
    import shaped_head as SH
    fc = face_of(P, face); S = SH.plan(P, plans, K, outline, fc); off = plans[0][3]
    plans[0] = ("head", HEAD, S, off); one = bool(S["shape"].o.get("genal_one", 0.0) > 0.5 and getattr(S["shape"], "corner_horn", False))   # outline genal_one; a spine moved along the margin (genal_at) stays as built
    if one and not (S["shape"].spine_leaves() and not S["shape"].vault_corner(fc)): one = False   # ... and so do a spine that does not carry on from the margin and a head that stands over its genal corner (an agnostid)
    S["shape"].ridge_in_plate = not one; S["shape"].follow_margin = S["shape"].clear_root = one
    if one: S["shape"].LEAD_W = 5.0                                 # the ridge runs five root widths forward along the side border (three as built), so it rises slowly
    nu, nv = 401, 201                                                       # sampled directly: the generator's smoothing
    sh = S["shape"]; k = S["scale"]                                         # (mesh.sample_grid's blur) would wipe the sculpt
    Ug, Vg = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv))
    xa = Ug * sh.Xmax; yf_, yr_ = sh.edges(np.abs(xa))
    xs = k * xa; ys = S["flap"] + k * (yr_ - Vg * (yr_ - yf_)); zs = S["zfun"](xs, ys)
    y = ys + off; ga = J["gap_axial"]
    yr = plans[1][3] - 0.5 * ga
    top = np.maximum(zs, 0.6)                                               # solid to the bed everywhere; pocket_head clears the body
    head = M._closed(np.c_[xs.ravel(), y.ravel(), top.ravel()], np.c_[xs.ravel(), y.ravel(), np.zeros(top.size)], zs.shape[0], zs.shape[1])
    # the rear block (10 Oct 2026): the socket half is pasted in the strip |x| <= K.w from sock_start to the rear face; a
    # head whose rear margin ends ahead of that (phacops on a plain body) left the socket as a loose body. As the
    # isopod head's HEAD_FILL does, a block of the strip's width runs from 20 print mm ahead of the rear face to the
    # rear face, up to the head's own top where the head is overhead and to just over the strip's top where it is not.
    sK = K["s"]; w_f, L_f, Z_f = 16.0 * sK, 20.0 * sK, 30.0 * sK; Z_lo = 23.0 * sK
    FX, FY = np.meshgrid(np.linspace(-w_f, w_f, 41), np.linspace(yr - L_f, yr, 41))
    o = np.c_[FX.ravel(), FY.ravel(), np.full(FX.size, 1e3)]
    locs, ri, _ = head.ray.intersects_location(o, np.tile((0, 0, -1.0), (len(o), 1)), multiple_hits=True)
    ht = np.full(len(o), -1.0); np.maximum.at(ht, ri, np.asarray(locs).reshape(-1, 3)[:, 2] if len(locs) else np.zeros(0))
    over = (ht > 0.3).reshape(FX.shape)
    # 2 Nov 2026: the block stands at Z_lo only BEHIND the head (between its rear margin and the rear face, where the socket
    # needs it); beside or ahead of a short, narrow-fronted head the old rule stood it up as tall slabs outside the head
    behind = np.zeros_like(over)
    for j in range(over.shape[1]):
        rows_ = np.nonzero(over[:, j])[0]
        if len(rows_): behind[rows_.max() + 1:, j] = True                   # FY increases toward the rear face
    fz = np.where(over, np.minimum(ht.reshape(FX.shape), Z_f), np.where(behind, Z_lo, 0.3))
    fill = M._closed(np.c_[FX.ravel(), FY.ravel(), fz.ravel()], np.c_[FX.ravel(), FY.ravel(), np.zeros(FX.size)], FX.shape[0], FX.shape[1])
    head = M.from_manifold(_force(M.to_manifold(head) + M.to_manifold(fill)))
    head = max(head.split(only_watertight=False), key=lambda b: b.volume)
    pieces = genal_piece_solids(S, off, fc)                                  # 1 Nov 2026: the genal piece, its own solid, aimed anywhere
    if pieces: head = M.from_manifold(_force(M.to_manifold(head) + M.to_manifold(M.union(*pieces))))
    # the preset's ornaments, as isopod_head places them: on this head's own surface
    zt = lambda x_, y_: float(S["zfun"](np.array([abs(x_)]), np.array([y_ - off]))[0])
    extra = []; Lc = float(S["Lc"]); margin = float(S["margin"]); E = S["eye"]
    if P.get("eyeSolid", 0) > 0.5 and P["eyeSize"] > 0.01 and not E["blind"]:
        x, ye, R = E["xe"], E["ye"] + off, E["eR"]
        EP = HEAD.eye_params(P, R); eye, n_lens = HEAD.eye_solid(**EP)
        if EP["stalk"] > 0.05: z = zt(x, ye) - 0.3 + EP["stalk"]
        else: z = min([zt(x, ye)] + [zt(x + R * np.cos(a), ye + R * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]) - 0.3
        e = eye.copy(); e.apply_translation((x, ye, z)); extra += [e, M.mirror_x(e)]
    y_rear = S["flap"] + off; y_front = float(S["outline"](0.0, 1.0)[1]) + off
    extra += margin_fringe(sh, S, k, off, Lc)                               # 2 Nov 2026: a fringe of small spines along the side margin
    # the grafted spines, through the same function as the pin head (anatomy.head.spine_ornaments, 23 Oct 2026):
    # occipital (tines, bend), prong (bend), frontal spine, genal horns. The genal angle is the shape's own (xg, yg).
    yo = y_rear - 0.07 * Lc; xg_, yg_ = k * sh.xg, S["flap"] + off + k * sh.yg
    z_occ = zt(0.0, yo) - 1.0 + 0.4                                        # the occipital root, 0.6 under the crown
    spines = lambda P_, yo=yo, z_occ=z_occ, dyg=0.0: HEAD.spine_ornaments(P_, Lc=Lc, margin=margin, wh=xg_, y_front=y_front, y_rear=y_rear + (yo - (y_rear - 0.07 * Lc)),
                                                                          z_occ=z_occ, z_genal=lambda x, y: zt(x, y), yr_genal=yg_ + 1.5 - dyg)
    BEND_OF = dict(occipitalSpine="occipitalBend", headProngs="headProngBend", frontSpine="frontSpineBend", genalHorns="genalHornBend")
    for nm, solids, how in spines(P):
        # a spine whose root ring or recurved tip comes down under the head's own flap (the 2 mm plate over segment 0's
        # lip, where the crown is a thin shell) would be hit by the body's curl (24 Oct 2026, the spine audit: Koneprusia's
        # occipital, whose root sat on the flap -- moved forward above). A bend is eased 10 degrees at a time until the
        # spine clears. The note travels with the build.
        bad = [why for s_ in solids for ok, why in [_spine_clear(s_, head, [])] if not ok]
        if bad and nm == "occipitalSpine":                                 # its root sits 0.07 Lc ahead of the rear edge: on the 2 mm flap over segment 0's
            for shift in np.arange(0.5, 6.01, 0.5):                         # lip, where its base (deeper than the plate) hangs into the joint -- move it forward
                yo2 = yo - shift; z2 = float(_tops(head, [0.0], [yo2])[0])
                if not np.isfinite(z2): break
                cand = [e for e in spines(P, yo2, z2 - 0.6) if e[0] == nm]
                if cand and all(_spine_clear(s_, head, [])[0] for s_ in cand[0][1]):
                    solids = cand[0][1]; ROWS_INFO.setdefault("free_notes", []).append(f"head {nm}: root moved {shift:.1f} mm forward, off the flap onto the solid crown ({bad[0]})"); bad = []; break
        if bad and nm == "genalHorns":                                     # the horn's root sits at the genal angle, on the flap behind the rear joint
            for shift in np.arange(0.5, 6.01, 0.5):                         # plane: its collar can dip under the 2 mm plate -- move the root forward
                cand = [e for e in spines(P, dyg=float(shift)) if e[0] == nm]
                if cand and all(_spine_clear(s_, head, [])[0] for s_ in cand[0][1]):
                    solids = cand[0][1]; ROWS_INFO.setdefault("free_notes", []).append(f"head {nm}: roots moved {shift:.1f} mm forward, off the flap ({bad[0]})"); bad = []; break
        key = BEND_OF.get(nm)
        if bad and key and abs(float(P.get(key, 0.0))) > 1e-9:
            b0 = float(P[key]); step = -10.0 if b0 > 0 else 10.0
            for b in np.arange(b0 + step, 0.0 if b0 > 0 else -1e-9, step):
                cand = [e for e in spines(dict(P, **{key: float(b)})) if e[0] == nm]
                if cand and all(_spine_clear(s_, head, [])[0] for s_ in cand[0][1]):
                    solids = cand[0][1]; ROWS_INFO.setdefault("free_notes", []).append(f"head {nm}: {key} {b0:.0f} -> {b:.0f} so it clears the head's flap ({bad[0]})"); break
            else: ROWS_INFO.setdefault("free_notes", []).append(f"head {nm}: {bad[0]} (no bend clears it; built as set)")
        elif bad: ROWS_INFO.setdefault("free_notes", []).append(f"head {nm}: {bad[0]} (built as set)")
        extra += solids
        for s_ in solids: LAST_ORNAMENTS.append(dict(part=0, name=nm, solid=s_, before=head))
    return M.union(head, *extra) if extra else head


ROWS_INFO = {}

# 12 Nov 2026 -- THE POCKET: the shaped head keeps its own shape everywhere and is solid to the bed; where body parts lie under
# it (top down, through the curl) its underside is hollowed to clear them, leaving a roof ROOF thick. Nothing is lifted, nudged
# or trimmed: the lift (and the nudge, the two trims and the envelope that spread it along the spine) made the floating box at
# a spine's tip, the step beside it and the tall slab. Where there is no room for a roof the body gives (the head-clearance sweep).
ROOF = 2.0          # the roof left over a pocket, model mm (= WALL)


def pocket_head(Hm, W, plans, PV, ga, y_rear):
    """The head (Manifold) with its underside hollowed where the parts behind it pass under it, at rest and through the curl."""
    n = len(plans); bits = []; gx = 0.45 * ga
    hb = _man_bounds(Hm); low = Hm.translate((0, 0, -ROOF))                 # only below the roof
    for k in range(1, n):
        b = _man_bounds(W[k])
        if b[0][1] > y_rear + 1.0: break
        # each part cropped to the head's reach BEFORE it is grown and swept, and each pose cut to the head at once: the
        # whole swept body as one union ran a spiny animal (lichid, odontopleurid) out of memory
        near = crop(W[k], (hb[0][0] - 2, b[0][1] - 2, -5.0), (hb[1][0] + 2, hb[1][1] + 6.0, hb[1][2] + 5.0))
        if not near.num_tri(): continue
        grown = Manifold.batch_boolean([near.translate(t) for t in [(0, 0, 0), (gx, 0, 0), (-gx, 0, 0), (0, gx, 0), (0, -gx, 0), (0, 0, GAP_Z)]], OpType.Add)
        for a in np.arange(0.0, CURL / k + 1e-9, CURL_CLEAR_STEP / k):
            bit = _force(grown.transform(pose(PV, [float(a)] * len(PV))[k][:3, :]) ^ low)
            if bit.num_tri(): bits.append(bit)
    if not bits: return Hm
    cut = Manifold.batch_boolean(bits, OpType.Add)
    e = 0.05                                                                # the cut a hair proud of the head's walls: its mouth goes clean through (coincident walls left specks)
    cut = Manifold.batch_boolean([cut.translate(t) for t in [(0, 0, 0), (e, 0, 0), (-e, 0, 0), (0, e, 0), (0, -e, 0)]], OpType.Add)
    out, _ = _largest(_force(Hm - cut))
    return out


PRINT_MIN_R = 0.6   # 25 Oct 2026: the thinnest spine radius at print size, mm (a 1.2 mm round spine prints and survives handling in PLA)
DEFAULT_HEAD = "diagram"   # 25 Oct 2026: build()'s default head -- the head style 'diagram' (the crescent on the isopod head piece is head="isopod")

PREVIEW = False   # 25 Oct 2026: set by build(preview=True) -- the pieces as drawn, ornaments on, WITHOUT the joint clearances (the
                  # 30-degree curl sweeps are three quarters of a build). For the viewer to show the animal in seconds; never printed.

# ---- 10 Nov 2026: the print's size. Every preset was built at the isopod's own 18 mm pitch per segment (223-596 mm long,
# 1-3 L of plastic) with the joint kit fixed at jointScale (0.6) of the isopod's whatever the animal's size. The isopod
# model itself, scaled down whole to 1/2 and 1/3, still prints and articulates (Claire, 10 Nov), so the default print now
# scales the whole animal, joints included, to a hand-held size.
HAND_SIZE = True          # printLength 0 = hand size (False: the isopod's 18 mm pitch, as before 10 Nov 2026)
HAND_MM = 240.0           # the longest side of the printed animal (plan), mm (11 Nov 2026: 160 -> 240, 1.5x bigger prints)
KIT_MIN = 1.0 / 3.0       # the smallest joint kit, x the isopod's: the isopod printed whole at 1/3 still articulates (10 Nov 2026)
SIZE_TOL = 0.04           # rebuild once when the measured size is off the target by more than this
ISO_CLEAR = 0.244         # the isopod kit's ball-socket clearance at 1:1, mm (measured on its STL, 10 Nov 2026); scales with the kit
ISO_BALL_D = 11.5         # its ball's diameter at 1:1, mm
_EXTENT18 = {}            # animal -> its longest plan side at the isopod's pitch (print mm), from the last build


def hand_ratio(E18, fit18=1.0, hand=None):
    """The print / the isopod-pitch print for an animal whose longest side at the isopod's pitch is E18 mm: HAND_MM over
    E18, never above 1 (a small animal is not enlarged) and never below the size at which the joint that fits its
    shortest segment would be smaller than KIT_MIN of the isopod's. fit18 = the largest kit (x the isopod's) its shortest
    thoracic segment holds at the isopod's pitch (that row's print length / the isopod's 17 mm piece)."""
    hand = HAND_MM if hand is None else float(hand)
    return float(min(1.0, max(KIT_MIN / max(float(fit18), 1e-6), hand / max(float(E18), 1e-6))))


def hand_kit(ratio, fit18, cap):
    """The joint kit (x the isopod's) at print ratio `ratio`: the size it was (cap = jointScale) while the shortest segment
    holds it, else the largest that segment holds -- never below KIT_MIN (hand_ratio keeps the print big enough for that)."""
    return float(max(KIT_MIN, min(float(cap), float(fit18) * float(ratio))))


def kit_fit18(rows_):
    """The largest joint kit (x the isopod's) the shortest thoracic row holds at the isopod's pitch: the kit's piece is the
    isopod's 17 mm at 1:1 and must fit inside the row (rows.MIN_JOINT_MM), so its print length / 17."""
    import rows as RW
    th = [r["len"] for r in rows_ if r["kind"] == "thorax"] or [r["len"] for r in rows_]
    return float(min(th) * RW.default_scale(rows_) / RW.MIN_JOINT_MM)


# ---- 27 Nov 2026: joints big enough to print loose. One kit serves the whole animal and the SHORTEST thoracic row sets
# it, so a body whose rows shorten to the rear (the harpetid's drawing: 7.7 -> 4.2 mm) got joints 0.35 x the isopod's
# (a 4 mm ball) at hand size while its front rows could hold 0.6. Claire's prints (26 Nov): the harpetid at 0.35 came
# off the bed fused and stiff; the ptychopariid at 0.50 moves. So a hand-sized build now aims at KIT_SAFE: the thoracic
# rows are levelled just as far as that takes (the short ones lengthened, the long ones shortened, their sum and count
# kept), then the print may grow up to the bed; an animal that still falls short is built as before and says so.
KIT_SAFE = 0.5            # the joint kit, x the isopod's, that printed loose (the ptychopariid; a 5.75 mm ball, 0.12 mm clearance)
BED_MM = 256.0            # a hand-sized print may grow to this for KIT_SAFE joints (blueprint.BED_MM)


def level_lens(lens, need):
    """Thoracic row lengths with none shorter than `need` and the same sum: the short rows raised to `need`, the longer
    ones scaled down together (never below `need`). When even equal rows fall short (mean < need) all are made equal --
    the most the shortest can get. None when there is nothing to do."""
    L = np.asarray(lens, float); n = len(L)
    if n == 0 or L.min() >= need - 1e-9: return None
    total = float(L.sum())
    if total / n <= need:
        return None if L.max() - L.min() < 1e-9 else [total / n] * n
    low = L < need
    for _ in range(n + 1):
        c = (total - need * low.sum()) / L[~low].sum(); new = (L * c < need) | low
        if (new == low).all(): break
        low = new
    return [float(need if low[i] else L[i] * c) for i in range(n)]


def with_lens(spec, rows_, lens):
    """`spec` with its thoracic rows' lengths set to `lens` (in order): in the explicit list when it has one, else as
    per-row edits on top of whatever edits it carries. rows_ = the resolved rows (rows.plans(...)['rows'])."""
    spec = dict(spec or {}); it = iter(lens)
    idx = [i for i, r in enumerate(rows_) if r["kind"] == "thorax"]
    if spec.get("list") is not None:
        lst = [dict(r) for r in spec["list"]]
        for i in idx: lst[i]["len"] = round(next(it), 4)
        spec["list"] = lst; return spec
    edits = {str(k): dict(v) for k, v in (spec.get("rows") or {}).items()}
    for i in idx: edits.setdefault(str(i), {})["len"] = round(next(it), 4)
    spec["rows"] = edits; return spec


def joint_plan(P, rows, R0, E18):
    """The hand-sized build's rows and size for KIT_SAFE joints. rows: the body spec; R0 = rows.plans(P, rows); E18 = the
    animal's longest plan side at the isopod's pitch. Returns dict(rows, s18, fit, E18, hand, levelled): the spec to
    build (levelled or as given), its pitch scale and kit fit, E18 in that scale, the size to aim at (HAND_MM..BED_MM),
    and the thoracic lengths before / after when it levelled (model mm)."""
    import rows as RW
    s18 = RW.default_scale(R0["rows"]); fit = kit_fit18(R0["rows"]); out = dict(rows=rows, s18=s18, fit=fit, E18=float(E18), hand=HAND_MM, levelled=None)
    if rows.get("shield") is not None: return out                              # the shield component lays its own rows out
    sigma = s18 * min(1.0, HAND_MM / float(E18))                               # print mm per model mm at hand size
    th = [r["len"] for r in R0["rows"] if r["kind"] == "thorax"]
    new = level_lens(th, RW.MIN_JOINT_MM * KIT_SAFE / sigma) if th else None
    if new is not None:
        spec = with_lens(rows, R0["rows"], new); R1 = RW.plans(P, spec, strict=False); s18b = RW.default_scale(R1["rows"])
        out.update(rows=spec, s18=s18b, fit=kit_fit18(R1["rows"]), E18=float(E18) * s18b / s18,   # the same animal in model mm: only the pitch scale moved
                   levelled=dict(before=[round(float(v), 3) for v in th], after=[round(float(v), 3) for v in new]))
    k = out["fit"] * min(1.0, HAND_MM / out["E18"])                            # the kit it would get at hand size
    if k < KIT_SAFE - 0.005 and out["E18"] > HAND_MM: out["hand"] = float(min(BED_MM, HAND_MM * KIT_SAFE / max(k, 1e-6)))
    return out


def _extent_print(parts, s):
    """The longest side of the flat animal in plan, print mm (parts in model mm; print = model / s)."""
    b = np.array([p.bounds for p in parts if p is not None and len(p.vertices)])
    lo, hi = b[:, 0, :2].min(0), b[:, 1, :2].max(0)
    return float((hi - lo).max() / s)


def _extent18_file():
    return os.path.join(HEAD_CACHE, "extent18.json")


def _extent18_get(key):
    """The remembered size of an animal at the isopod's pitch: this process's, else the one on disk (it survives restarts
    and redeploys; a stale entry -- the builder changed -- only makes one build a few per cent off, and is replaced by it)."""
    if key in _EXTENT18: return _EXTENT18[key]
    try:
        v = json.load(open(_extent18_file())).get(key)
        if v: _EXTENT18[key] = float(v); return float(v)
    except (OSError, ValueError): pass
    return None


def _extent18_put(key, E18):
    _EXTENT18[key] = float(E18)
    try:
        f = _extent18_file(); os.makedirs(os.path.dirname(f), exist_ok=True)
        try: d = json.load(open(f))
        except (OSError, ValueError): d = {}
        d[key] = round(float(E18), 3)
        if len(d) > 5000: d = dict(list(d.items())[-4000:])
        tmp = f + ".part"; json.dump(d, open(tmp, "w")); os.replace(tmp, f)
    except OSError: pass


def _size_key(P, head, face, outline, rows):
    import hashlib
    blob = json.dumps(dict(P=schema.param_hash(P), head=head, face=face, outline=outline, rows={k: v for k, v in (rows or {}).items() if k != "print_scale"}),
                      sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def _build_rows(P, head, face, outline, rows, kit=None, s18=None):
    """The rows-model build. kit None: the joint kit at P's jointScale and the gaps between the pieces constant in print mm
    (an explicit printLength, as before). kit = a number: the kit at that x the isopod's; the gaps between the pieces stay
    as they were while the kit does, and shrink with it below that (the hand-sized print, 10 Nov 2026)."""
    import rows as RW
    R = RW.plans(P, rows, kit=kit); s = 1.0 / R["scale"]
    T0 = BALL.pose(P, [0.0] * (int(P["segCount"]) + 1))                         # the head and row 0 where placed_plans puts them
    plans = [("head", HEAD, HEAD.plan(P), T0[0][1, 3])] + [(n, m, S, T0[1][1, 3] + off) for (n, m, S, off) in R["parts"]]
    cap = float(P.get("jointScale", 1.0) or 1.0)
    g = BALL.ISO_PITCH * s * (1.0 if kit is None else min(1.0, float(kit) / cap))   # the joint gaps: print mm, shrinking with a kit below its size
    J = dict(gap_axial=BALL.GAP_AXIAL_FRAC * g, gap_vertical=BALL.GAP_VERT_FRAC * g, gap_lateral=BALL.GAP_LAT_FRAC * g)
    K = iso_kit(P, s=s, kit=(float(P.get("jointScale", 1.0) or 1.0) if kit is None else float(kit))); PV = pivots(plans, J, K)
    ROWS_INFO.clear(); ROWS_INFO.update(groups=R["groups"], scale=R["scale"], term_spine=R["term_spine"], rows=R["rows"], model=R["model"], free_spines=R.get("free_spines", []), domes=R.get("domes", []), textures=R.get("textures", []), grooves=R.get("grooves", []),
                                        margin_spines=R.get("margin_spines", []), kit=K["kit"], hand=(kit is not None),
                                        kit_floor=(kit is not None and float(kit) <= KIT_MIN + 1e-9), s18=s18)
    return _build(P, head, face, outline, plans, J, K, PV, shell=(R["model"] == "slab"), term_spine=R["term_spine"])


def build(P, head=None, face=None, outline=None, rows=None, preview=False):
    global PREVIEW; PREVIEW = bool(preview)
    """head: 'isopod' (the crescent head made on the isopod's head piece, crescent_head.py; the default), 'shaped'
    (a parametric outline, shaped_head.py, with `outline` and `face`), or 'generator' (the classic anatomy head).
    rows (10 Oct 2026): a body spec for the rows model (isopod_model/rows.py: per-row length / width / trajectory,
    fused groups, its own print scale). None = the preset's thorax and tail as before. The spec's "model" picks the
    surface: "thorax" (default) = the generator's own segment and tail plans with the rows' numbers, built exactly
    as the preset is (solid to the bed, plate over lip, the isopod's middle) -- an unedited spec is the preset's
    build; "slab" = the tergite slab, a WALL-thick shell on the joint strip.
    head=None (25 Oct 2026): DEFAULT_HEAD; any head-style name is drawn on its own outline (face and outline from head_styles)."""
    if head is None or head not in ("isopod", "shaped", "generator"):
        import head_styles as HS
        st = DEFAULT_HEAD if head is None else head
        face = HS.style(st)[0] if face is None else face; outline = HS.outline(st) if outline is None else outline; head = "shaped"
    auto = float(P.get("printLength", 0.0) or 0.0) <= 0 and HAND_SIZE        # 10 Nov 2026: printLength 0 = hand size (see hand_ratio)
    if rows is None and (auto or float(P.get("printLength", 0.0) or 0.0) > 0): rows = {}   # 25 Oct 2026: a print length goes through the rows model
    if rows is not None:
        import rows as RW
        if not auto: return _build_rows(P, head, face, outline, rows, kit=None)
        # 10 Nov 2026: the hand-sized print. The whole animal -- plates, joint kit, the kit's ball-socket clearance and the
        # gaps between the pieces -- is scaled together, as the isopod scaled whole (it still articulates at 1/2 and 1/3), so
        # the longest side is HAND_MM. The joints keep their size (jointScale) while the shortest segment holds them, shrink with
        # the segments below that, and never go below KIT_MIN of the isopod's; where that floor binds the animal stays as big
        # as the floor needs. The build is self-similar in the print scale (only PRINT_MIN_R is absolute,
        # and it thickens spines, not lengthens them), so one measured build fixes the scale: its extent / the ratio it was
        # built at = the extent at the isopod's pitch. Remembered per animal, so the next build (the full one after a preview)
        # goes straight to the size.
        cap = float(P.get("jointScale", 1.0) or 1.0)
        if rows.get("print_scale"):                                              # a body that pins its own print scale keeps it;
            R0 = RW.plans(P, rows, strict=False); s18 = RW.default_scale(R0["rows"]); fit = kit_fit18(R0["rows"])   # its joints still follow it
            return _build_rows(P, head, face, outline, rows, kit=hand_kit(float(rows["print_scale"]) / s18, fit, cap), s18=s18)
        R0 = RW.plans(P, rows, strict=False); s18 = RW.default_scale(R0["rows"]); fit = kit_fit18(R0["rows"])
        key = _size_key(P, head, face, outline, rows)
        E18 = _extent18_get(key)
        if E18 is None:                                                          # not measured yet: a preview (the pieces as drawn, no
            r0 = hand_ratio(float(P["length"]) * s18 * 1.1, fit)                 # clearances -- about a quarter of a build) at a guess gives
            keep = PREVIEW; PREVIEW = True                                       # the size, then ONE build at it. (10 Nov 2026: building twice
            try: pv = _build_rows(P, head, face, outline, dict(rows, print_scale=s18 * r0), kit=hand_kit(r0, fit, cap), s18=s18)   # ran past the
            finally: PREVIEW = keep                                              # site tunnel's ~100 s and every queued build failed with its
            E18 = _extent_print(pv[0], pv[3]["s"]) / r0; del pv; gc.collect()    # HTML error page)
        JP = joint_plan(P, rows, R0, E18); s18_0 = s18                           # 27 Nov 2026: joints of KIT_SAFE where the animal allows (see KIT_SAFE)
        rows, s18, fit, E18 = JP["rows"], JP["s18"], JP["fit"], JP["E18"]
        ratio = hand_ratio(E18, fit, JP["hand"]); kit = hand_kit(ratio, fit, cap)
        out = _build_rows(P, head, face, outline, dict(rows, print_scale=s18 * ratio), kit=kit, s18=s18)
        ROWS_INFO.update(levelled=JP["levelled"], hand_mm=JP["hand"], kit_short=bool(kit < KIT_SAFE - 0.005))
        _extent18_put(key, _extent_print(out[0], out[3]["s"]) / ratio * s18_0 / s18)   # remembered (also on disk) for the next build of this animal, in the scale of its rows as given
        return out
    ROWS_INFO.clear()
    plans = placed_plans(P)
    J, d, zj, y_piv = BALL.geometry(P); K = iso_kit(P); PV = pivots(plans, J, K)
    return _build(P, head, face, outline, plans, J, K, PV)


def _plan_sig(S):
    """What decides a thoracic part's geometry besides its neighbours: its rows (the rows model) or its plan scalars
    (the preset's thorax: width, spine, pitch, heights -- everything else in thorax.plan is P, shared by all)."""
    if S.get("rows") is not None and ROWS_INFO.get("rows"):
        return json.dumps([ROWS_INFO["rows"][i] for i in S["rows"]], sort_keys=True)
    return json.dumps([round(float(S.get(k, 0.0)), 9) for k in ("w", "X_tip", "d", "h", "a", "margin", "rise", "t", "ovl")])


def repeats(plans, parts, head_reach):
    """{k: j}: part k is the same as part j (< k) moved along the axis. Same rows (or plan) as its own, as the part
    ahead (its lip is cut under that plate) and as the part behind (its plate lies over that lip), and neither
    within the head's reach (the horns are cleared against those). The head and the tail are never repeats.
    11 Oct 2026: the editor's "+ row" copies rows, so a body of copies builds its segment once."""
    n = len(plans); sig = ["head"] + [_plan_sig(plans[k][2]) for k in range(1, n - 1)] + ["tail"]
    near = [parts[k].bounds[0][1] <= head_reach for k in range(n)]
    key = {k: (sig[k - 1], sig[k], sig[k + 1], near[k]) for k in range(1, n - 1)}
    seen = {}; out = {}
    for k in range(1, n - 1):
        if key[k] in seen: out[k] = seen[key[k]]
        else: seen[key[k]] = k
    return out


STAGE_SECONDS = {}   # of the last build: {stage: seconds} (for profiling; printed by build.py --time)


HEAD_CACHE = os.environ.get("TRILO_HEAD_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "heads_cache"))   # not under web/cache: app._evict sweeps that
HEAD_CACHE_MAX = 40
_HEAD_SIG = None
def _head_sig():
    """A hash of the head builders' source: a code change never serves a stale head."""
    global _HEAD_SIG
    if _HEAD_SIG is None:
        import hashlib; h = hashlib.sha1(); here = os.path.dirname(os.path.abspath(__file__))
        for f in ("body.py", "shaped_head.py", "crescent_head.py", "head_styles.py", "../anatomy/head_crescent.py", "../anatomy/head.py", "../mesh.py", "../fields.py",
                  "../anatomy/common.py", "../anatomy/genal.py", "../anatomy/organic.py"):           # 24 Oct 2026: the spines' builder was missing -- a spine change served stale heads
            try: h.update(open(os.path.join(here, f), "rb").read())
            except OSError: pass
        _HEAD_SIG = h.hexdigest()[:10]
    return _HEAD_SIG


def _head_key(P, head, face, outline, plans, J, K, PV):
    """What the head's mesh depends on: the preset, the head kind, its face and outline, the body's rows (the head is
    sized to the thorax and the shaped head's spines keep clear of the body's reach), the first pivot, the kit scale,
    the gaps, and the builders' source."""
    import hashlib
    if head == "isopod":
        # the crescent head reads the body through two numbers: the first segment's reach across (its width with
        # spines) and the tallest thorax piece; a body edit that changes neither reuses the head
        S1 = plans[1][2]; w_seg = max(abs(S1["outline"](u, v)[0]) for u in np.linspace(-1, 1, 401) for v in (0.0, 0.5, 1.0))
        z_thorax = max(float(M.sample_grid(Sk["outline"], Sk["zfun"], 61, 31)[2].max()) for _, _, Sk, _ in (plans[1:-1] or plans[1:]))
        body = dict(w_seg=round(w_seg, 6), z_thorax=round(z_thorax, 6), head_off=round(float(plans[0][3]), 6))
    else:                                                                   # the shaped head keeps its spines clear of every segment's reach
        rows = ROWS_INFO.get("rows") if ROWS_INFO else None
        body = dict(rows=rows, groups=ROWS_INFO.get("groups") if ROWS_INFO else None, n=len(plans), offsets=[round(float(o), 6) for _, _, _, o in plans])
    blob = json.dumps(dict(P=schema.param_hash(P), head=head, face=face, outline=outline, body=body, pv0=[round(float(v), 6) for v in PV[0]],
                           s=round(float(K["s"]), 9), J={k: round(float(v), 9) for k, v in J.items() if isinstance(v, (int, float))}, sig=_head_sig()), sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def _head_cached(P, head, face, outline, plans, J, K, PV):
    """The head and its underside U from the disk cache, or built and stored. 11 Oct 2026: the head is 9 s of a build
    and the editor loop changes only the rows; the same head need not be built twice. For the shaped head the plan
    (functions; cheap) is recomputed and the mesh (the booleans) cached."""
    key = _head_key(P, head, face, outline, plans, J, K, PV); f = os.path.join(HEAD_CACHE, key + ".npz")
    try:
        if os.path.exists(f):
            d = np.load(f, allow_pickle=False)
            H = trimesh.Trimesh(d["v"], d["f"], process=False); H.metadata["notes"] = json.loads(str(d["notes"]))
            if head == "shaped":
                import shaped_head as SH
                plans[0] = ("head", HEAD, SH.plan(P, plans, K, outline, face_of(P, face)), plans[0][3])   # the plan is not cached: it is functions
                return H, None
            X0, Y0, step, hb = float(d["X0"]), float(d["Y0"]), float(d["step"]), d["hb"]
            return H, _underside_fn(X0, Y0, step, hb)
    except Exception as ex:
        print("head cache: ignoring", f, ex, file=sys.stderr)
    if head == "shaped": H = shaped_head(P, plans, PV, K, J, outline, face); U = None; extra = {}
    else: H, U, (X0, Y0, step, hb) = isopod_head(P, plans, J, PV, K, face=face, _grid=True); extra = dict(X0=X0, Y0=Y0, step=step, hb=hb)
    try:
        os.makedirs(HEAD_CACHE, exist_ok=True); tmp = f + ".part.npz"
        np.savez(tmp, v=np.asarray(H.vertices, np.float64), f=np.asarray(H.faces, np.int64), notes=json.dumps(H.metadata.get("notes", [])), **extra); os.replace(tmp, f)
        old = sorted((os.path.getmtime(os.path.join(HEAD_CACHE, g)), g) for g in os.listdir(HEAD_CACHE) if g.endswith(".npz"))
        for _, g in old[:-HEAD_CACHE_MAX]: os.remove(os.path.join(HEAD_CACHE, g))
    except Exception as ex:
        print("head cache: could not store", f, ex, file=sys.stderr)
    return H, U


def _underside_fn(X0, Y0, step, hb):
    """The isopod head's underside as a function (x, y) -> z, +inf where the head is not overhead (bilinear on the ray
    grid; at the head's edge the lowest corner)."""
    nx, ny = hb.shape[1], hb.shape[0]
    def U(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        fx = np.clip((x - X0) / step, 0, nx - 1.001); fy = (y - Y0) / step
        out = np.full(np.broadcast(x, y).shape, np.inf)
        ok = (fy >= 0) & (fy <= ny - 1.001)
        i = fx.astype(int); j = np.clip(fy, 0, ny - 1.001).astype(int); tx = fx - i; ty_ = np.clip(fy, 0, None) - j
        c = [hb[j, i], hb[j, i + 1], hb[j + 1, i], hb[j + 1, i + 1]]
        allf = np.isfinite(c[0]) & np.isfinite(c[1]) & np.isfinite(c[2]) & np.isfinite(c[3])
        with np.errstate(invalid="ignore"):
            bil = (c[0] * (1 - tx) + c[1] * tx) * (1 - ty_) + (c[2] * (1 - tx) + c[3] * tx) * ty_
        low = np.minimum(np.minimum(c[0], c[1]), np.minimum(c[2], c[3]))  # at the head's edge: the lowest corner
        return np.where(ok, np.where(allf, bil, low), out)
    return U


# ---- forked workers (Linux): the plans are closures, so the work is handed over by fork, not by pickling
_POOL_CTX = {}
def _cutter_job(k):
    c = front_cutter(k, _POOL_CTX["plans"], _POOL_CTX["J"], _POOL_CTX["PV"], _POOL_CTX["K"], U=_POOL_CTX["U"] if k == 1 else None)
    return np.asarray(c.vertices, np.float64), np.asarray(c.faces, np.int64)   # (the cutter is never empty: a closed grid solid)

def _man(v, f):
    """a Manifold from vertex / face arrays; an empty one for no faces (a crop that caught nothing)"""
    v = np.asarray(v, np.float32).reshape(-1, 3); f = np.asarray(f, np.uint32).reshape(-1, 3)
    return Manifold(_MMesh(vert_properties=v, tri_verts=f)) if len(f) else Manifold()


def _arrays(man):
    mm = man.to_mesh(); return np.asarray(mm.vert_properties, np.float64).reshape(-1, 3)[:, :3] if len(mm.tri_verts) else np.zeros((0, 3)), np.asarray(mm.tri_verts, np.int64).reshape(-1, 3)


def _clear_job(args):
    """part k (arrays) less its neighbour ahead (arrays, already cropped) dilated by the gaps; the largest body kept."""
    pv, pf, nv, nf, gx, gy, gz = args
    part = _man(pv, pf); near = _man(nv, nf)
    out = _force(part - dilate(near, gx, gy, gz)) if near.num_tri() else part
    out, dropped = _largest(out); v, f = _arrays(out); return v, f, dropped


def _sweep_job(args):
    """part k (arrays) less the dilated head (arrays) at every pose (matrices, part frame), one at a time; largest body kept."""
    pv, pf, hv, hf, mats = args
    m = _man(pv, pf); HM = _man(hv, hf)
    if HM.num_tri():
        for T in mats: m = _force(m - HM.transform(np.asarray(T, float)))
    m, dropped = _largest(m); v, f = _arrays(m); return v, f, dropped


def _largest(man):
    """(the largest body of a manifold, the volume of the others): the flake rule, on a Manifold"""
    bits = man.decompose()
    if len(bits) <= 1: return man, 0.0
    bits = sorted(bits, key=lambda b: -abs(b.volume())); return bits[0], float(sum(abs(b.volume()) for b in bits[1:]))


def _man_bounds(man):
    b = man.bounding_box(); return np.array([[b[0], b[1], b[2]], [b[3], b[4], b[5]]], float)


def _cutter_pair(k):
    """(k, _cutter_job(k)): a cutter that says which part it is for, for an unordered pool."""
    return k, _cutter_job(k)


def _pool(n_jobs):
    """A fork pool for the CUTTER jobs when it helps (several jobs, several cores), else None (inline). Only numpy
    work goes to forked children. The Manifold jobs (the head sweep, the neighbour clearances) run inline: a forked
    child inherits the parent's TBB thread-pool state without its threads, and a large boolean then waits forever
    for workers that do not exist (11 Oct 2026: the giant stress case hung; small booleans run serially and passed);
    a spawned child re-imports the main module (the site), and Manifold does not release the GIL for threads. The
    job functions keep the stages self-contained all the same."""
    if WORKERS < 2 or n_jobs < 2 or os.name != "posix": return None
    import multiprocessing as mp
    try: return mp.get_context("fork").Pool(min(WORKERS, n_jobs))
    except Exception: return None


def _build(P, head, face, outline, plans, J, K, PV, shell=False, term_spine=0.0):
    """The chain. Parts live as Manifold objects between the stages (11 Oct 2026: the trimesh round trips were a
    fifth of the build) and come back as trimesh for the ornaments and the kit."""
    import time as _t; t0 = _t.time(); STAGE_SECONDS.clear()
    def lap(name):
        STAGE_SECONDS[name] = round(_t.time() - t0 - sum(STAGE_SECONDS.values()), 1)
    U = None; H = None; n = len(plans); _progress(0, 0, n)
    LAST_ORNAMENTS.clear(); LAST_AUDIT.clear()
    import anatomy.common as _C; _C.MIN_R = PRINT_MIN_R * float(K["s"])     # model mm (print = model / s)
    _OR.set_from(P)                                                         # the organic protocol's strength (1 Nov 2026)
    if head in ("isopod", "shaped"): H, U = _head_cached(P, head, face, outline, plans, J, K, PV)
    if H is not None and ROWS_INFO.get("free_spines"):                      # free spines standing on the head (24 Oct 2026): rooted on its built surface
        hs = [free_spine_solid(sd, H, P) for sd in ROWS_INFO["free_spines"] if float(sd["y"]) < plans[1][3]]
        hs = [h for pair in hs if pair for h in pair]
        for h in hs: LAST_ORNAMENTS.append(dict(part=0, name="free spine", solid=h, before=H))
        if hs: H = M.union(H, *hs)
    DOMES = []
    if ROWS_INFO.get("domes"):                                              # 9 Nov 2026: the domes (rows.dome_instances)
        import rows as _RW; DOMES = _RW.dome_instances(ROWS_INFO["domes"])
        if H is not None:
            hd = dome_solids_on([d for d in DOMES if float(d["y"]) < plans[1][3]], None, plans, H=H)
            for h_ in hd: LAST_ORNAMENTS.append(dict(part=0, name="dome", solid=h_, before=H))
            if hd: H = M.union(H, *hd)
    ROWS_INFO["tex_body"] = None
    if ROWS_INFO.get("textures"):                                           # 9 Nov 2026: the spike textures -- every spike over the head's
        import rows as _RW; TEX = _RW.texture_spikes(ROWS_INFO["textures"])  # footprint goes on the head (its rear flap lies over segment 0,
        if H is not None:                                                   # so "ahead of the first row" is not the test), the rest on the body
            on_h = np.isfinite(_tops(H, np.array([s["x"] for s in TEX]), np.array([s["y"] for s in TEX]))) if TEX else np.zeros(0, bool)
            ht = spike_texture_solids([s for s, o in zip(TEX, on_h) if o], H)
            if ht: H = M.union(H, *ht)
            ROWS_INFO["tex_body"] = [s for s, o in zip(TEX, on_h) if not o]
    ROWS_INFO["groove_body"] = None
    if ROWS_INFO.get("grooves") and H is not None:                          # 9 Nov 2026: grooves -- the head's carved here (any groove
        import rows as _RW                                                  # with a point over the head's footprint), the rest on the body
        G = ROWS_INFO["grooves"]
        on_h = [bool(np.isfinite(_tops(H, np.array([p[0] for p in g["pts"]], float), np.array([p[1] for p in g["pts"]], float))).any()) for g in G]
        H = grooves_on([g for g, o in zip(G, on_h) if o], None, H=H)
        ROWS_INFO["groove_body"] = [g for g, o in zip(G, on_h) if not o]
    lap("head")
    if not PREVIEW:
        _snap("plan", 0, n, dict(offsets=[float(pl[3]) for pl in plans], s=float(K["s"])))
        if H is not None: _snap("head", 0, n, lambda: H)
    parts = []
    for k in range(n):
        parts.append(build_part(k, plans, P, J, PV, U, shell=shell, strip_w=K["w"])); _progress(0, k + 1, n)
        if not PREVIEW and (k > 0 or H is None): _snap("drawn", k, n, lambda k=k: parts[k])
    lap("parts")
    if not PREVIEW and H is None: _snap("head", 0, n, lambda: parts[0])
    if PREVIEW:                                                             # the preview: the pieces as drawn, the spines on, no clearances
        if H is not None: parts[0] = H
        elif head not in ("isopod", "shaped"): parts[0] = head_ornaments(P, plans[0][2], parts[0])
        SKIPPED.clear(); body_ornaments(P, plans, parts); lap("ornaments")
        return parts, plans, PV, K
    rep = repeats(plans, parts, (H.bounds[1][1] + 1.0) if H is not None else -np.inf)
    global LAST_REPEATS; LAST_REPEATS = dict(rep)
    W = [M.to_manifold(m) for m in parts]                                   # the parts, as manifolds, through the stages
    def copy(k):
        """part k as a moved copy of its repeat"""
        j = rep[k]; W[k] = W[j].translate((0, plans[k][3] - plans[j][3], 0))
    # the front cutters: the lip's shape is the expensive part, and it needs only the plans -- forked workers compute
    # the cutter meshes in parallel; the subtractions run here
    # 10 Dec 2026: each cut is taken as its cutter comes back (rather than all at the end), so the build reports the
    # parts one by one. They are handed on in growth order -- the tail first (its cut needs nothing from the segments),
    # then the segments front to back -- each as soon as it and every part before it in that order is cut. A repeat is
    # copied once its source is cut; a tail that repeats a segment keeps its place at the end.
    order = list(range(1, n))
    if n > 2 and (n - 1) not in rep: order = [n - 1] + list(range(1, n - 1))
    todo = [k for k in order if k not in rep]
    _POOL_CTX.update(plans=plans, J=J, PV=PV, K=K, U=U); pool = _pool(len(todo))
    cut, nxt = set(), 0
    try:
        res = pool.imap_unordered(_cutter_pair, todo) if pool else map(_cutter_pair, todo)
        for k, (v, f) in res:
            W[k] = _force(W[k] - _man(v, f)); cut.add(k); _progress(1, len(cut), n)
            while nxt < len(order):
                k2 = order[nxt]
                if k2 in rep:
                    if rep[k2] not in cut: break
                    copy(k2); cut.add(k2); _progress(1, len(cut), n)
                elif k2 not in cut: break
                _snap("cut", k2, n, lambda k2=k2: M.from_manifold(W[k2])); nxt += 1
    finally:
        if pool: pool.close(); pool.join()
    for k2 in order[nxt:]:                                                  # what is left: repeats whose source came last
        if k2 in rep and k2 not in cut: copy(k2); cut.add(k2)
        _snap("cut", k2, n, lambda k2=k2: M.from_manifold(W[k2]))
    _progress(1, n - 1, n)
    lap("front cutters")
    J["_dropped"] = {}
    def flakes(k):
        W[k], dropped = _largest(W[k])
        if dropped > 0: J["_dropped"][k] = J["_dropped"].get(k, 0.0) + dropped
    ga = J["gap_axial"]
    if head in ("isopod", "shaped"):
        W[0] = M.to_manifold(H)
        if head == "shaped": W[0] = pocket_head(W[0], W, plans, PV, ga, H.bounds[1][1]); H = M.from_manifold(W[0])
        # the horns ride back over the first segments: each keeps clear of the head (dilated by the clearances) through
        # the whole curl
        HM = dilate(W[0], 0.45 * ga, 0.45 * ga, GAP_Z)
        # the horns' reach: the posed bounding boxes of every part the loop will clear, at every angle; the dilated
        # head is cropped to that box (what lies beyond it cannot meet a part, so the cut is the same)
        reach_lo = np.full(3, np.inf); reach_hi = np.full(3, -np.inf); in_loop = []
        for k in range(1, n):
            b = _man_bounds(W[k])
            if b[0][1] > H.bounds[1][1] + 1.0: break
            in_loop.append(k); amax = CURL if head == "isopod" else CURL / k
            corners = np.array([[x_, y_, z_, 1.0] for x_ in b[:, 0] for y_ in b[:, 1] for z_ in b[:, 2]])
            for a in np.arange(0.0, amax + 1e-9, CURL_CLEAR_STEP if head == "isopod" else CURL_CLEAR_STEP / k):
                c = (pose(PV, [a] * len(PV))[k] @ corners.T).T[:, :3]
                reach_lo = np.minimum(reach_lo, c.min(0)); reach_hi = np.maximum(reach_hi, c.max(0))
        if in_loop: HM = crop(HM, reach_lo - 2.0, reach_hi + 2.0)
        # A shaped head's spines can run the whole length of the body (harpetid prolongations, trinucleid needles),
        # so this loop reaches the rear segments and the tail. Curled 30 deg at every joint the tail has swung right
        # round to the head, and subtracting the head there cut the tail off (3 Oct 2026: harpes, cryptolithus, ampyx
        # built with a stump for a tail). The tail meeting the head is what STOPS the curl; it is not a clearance to
        # cut. For a shaped head each part is cleared only while it has turned less than CURL in total (k joints x a).
        # The crescent's horns reach three segments and its builds are approved: its angles are unchanged.
        # Each part's sweep is independent of the others' (the head is the same for all): the parts run in parallel.
        hv, hf = _arrays(HM); jobs = []
        for k in in_loop:
            amax = CURL if head == "isopod" else CURL / k
            mats = [np.linalg.inv(pose(PV, [a] * len(PV))[k])[:3, :] for a in np.arange(0.0, amax + 1e-9, CURL_CLEAR_STEP if head == "isopod" else CURL_CLEAR_STEP / k)]
            jobs.append((k, (*_arrays(W[k]), hv, hf, mats)))
        del HM; gc.collect()                                               # the dilated head is large; free it before the sweep
        results = [_sweep_job(a) for _, a in jobs]
        for (k, _), (v, f, dropped) in zip(jobs, results):
            W[k] = _man(v, f)
            if dropped > 0: J["_dropped"][k] = J["_dropped"].get(k, 0.0) + dropped
        gc.collect()
        lap("head clearance")
    else:
        W[0] = M.to_manifold(head_ornaments(P, plans[0][2], parts[0]))
    # every part keeps clear of the part ahead at rest: GAP_Z under it, and a little under half the axial gap beside it
    # (the designed gaps are untouched; this only removes material where the two would otherwise meet: the head's
    # ornaments, or anatomy the plate/lip rules do not describe). Each part is cleared against the part ahead as it
    # stands BEFORE its own clearance (that one removes material at its front, a pitch away from this part), so the
    # parts clear in parallel; a part whose front overlaps the part behind it is the forward-sweep case the manifest
    # flags, and the only one where the order would have mattered.
    g = np.array([0.45 * ga, 0.45 * ga, GAP_Z]) + 1.0; jobs = []
    for k in range(1, n):
        if k in rep: continue
        b = _man_bounds(W[k]); near = crop(W[k - 1], b[0] - g, b[1] + g)   # only what the part ahead has within this part's reach
        jobs.append((k, (*_arrays(W[k]), *_arrays(near), 0.45 * ga, 0.45 * ga, GAP_Z)))
    results = [_clear_job(a) for _, a in jobs]
    for (k, _), (v, f, dropped) in zip(jobs, results):
        W[k] = _man(v, f)
        if dropped > 0: J["_dropped"][k] = J["_dropped"].get(k, 0.0) + dropped
    for k in range(1, n):
        if k in rep: copy(k)
        _progress(2, k, n); _snap("joint", k, n)
    lap("neighbour clearance")
    parts = [M.from_manifold(w) for w in W]; del W                          # back to trimesh for the ornaments and the kit
    def copy(k):
        j = rep[k]; parts[k] = parts[j].copy().apply_translation((0, plans[k][3] - plans[j][3], 0))
    # the spines go on last: the clearances above shape the plates and lips, they never cut a spine. A spine that meets
    # another part through the curl is what stops the curl (the enrollment test finds it), not something to trim.
    SKIPPED.clear(); body_ornaments(P, plans, parts, skip=set(rep))
    for k in rep: copy(k)                                                  # the ornaments of a repeat are its source's
    lap("ornaments")
    audit_ornaments(parts, plans); lap("spine audit")
    if term_spine > 0.05:                                                 # the rows model's terminal spine, from the tail's tip, along the axis
        name, mod, S, off = plans[-1]; y_tip = off + float(S["outline"](0.0, 1.0)[1]); zt = _surface_z(parts[-1], 0.0, y_tip - 2.0, search=3.0) or S["margin"]
        parts[-1] = M.union(parts[-1], curved_spine(0.6 * S["margin"] + 0.6, 0.5, term_spine, (0, y_tip - 1.5, max(zt - 1.0, 1.2)), 0, 0.0,
                                                    float(P.get("termBend", 0.0)), 0.0))
    gc.collect()                                                          # release the per-part clearance intermediates before the middle paste
    paste_middle(parts, plans, PV, K, skip=set(rep))
    for k in rep: copy(k)
    relieve_head_joint(parts, PV)
    cut_at_bed(parts)                                                      # 10 Nov 2026: nothing below the bed
    _progress(3, 0, n)                                                     # = every part built
    lap("middle paste")
    global LAST_DROPPED; LAST_DROPPED = dict(J["_dropped"])                # flakes cut off by the clearances (model mm3)
    for k, v in clean_parts(parts, plans).items(): LAST_DROPPED[k] = LAST_DROPPED.get(k, 0.0) + v   # debris after the paste (11 Oct 2026)
    validate_parts(parts, plans)                                          # raises MeshError: nothing invalid leaves here
    audit_intact(parts, plans, K["s"]); lap("spine intact")
    lap("clean + validate"); gc.collect()
    return parts, plans, PV, K


LAST_BED_CUT = {}   # {part index: model mm3 cut off below the bed} in the last build


def cut_at_bed(parts):
    """Cut every part at z = 0 (10 Nov 2026). The pieces stand on the bed at z = 0, but a spine's root collar or a tail
    spine with a downward roll could reach below it (0.5-1.3 mm under the phacopid, odontopleurid, redlichiid and lichid
    tails at hand size, 1.6-3.1 mm at full size), and a slicer then lifts every other piece off the plate to put that point
    on it. What is below the bed is removed; the piece keeps its flat underside."""
    LAST_BED_CUT.clear()
    for k, m in enumerate(parts):
        lo, hi = m.bounds
        if lo[2] >= -1e-6: continue
        pad = 1.0 + float((hi - lo).max())
        cutter = M.box(hi[0] - lo[0] + 2 * pad, hi[1] - lo[1] + 2 * pad, hi[2] + pad, at=(0.5 * (lo[0] + hi[0]), lo[1] - pad, 0.0), align=("c", "min", "min"))
        before = M.volume(m)
        parts[k] = M.from_manifold(M.to_manifold(m) ^ M.to_manifold(cutter))
        LAST_BED_CUT[k] = float(before - M.volume(parts[k]))


def relieve_head_joint(parts, PV, to_deg=None, step_deg=1.0):
    """Let the cephalon joint J1 turn to HEAD_JOINT_DEG: cut from the HEAD only the material seg0 (kit included) sweeps through
    when J1 turns from CURL to to_deg with every other joint at rest. Nothing is cut at or below CURL, so the clearances that
    hold for every joint still hold; seg0 is untouched. Returns the volume removed (model mm3)."""
    to_deg = HEAD_JOINT_DEG if to_deg is None else to_deg
    if len(parts) < 2 or to_deg <= CURL + 1e-9: return 0.0
    Wh = M.to_manifold(parts[0]); W1 = M.to_manifold(parts[1]); v0 = float(Wh.volume())
    hb = _man_bounds(Wh)
    # 12 Nov 2026: seg0 is taken out of the head pose by pose (cropped to the head's box first). The poses' intersections used
    # to be unioned and subtracted once; with a head that is solid to the bed (the pocket) that union of twenty near-identical
    # slices ran a spiny animal out of memory. The result is the same solid.
    for a in np.arange(CURL, to_deg + 1e-9, step_deg):
        T = pose(PV, [float(a)] + [0.0] * (len(PV) - 1))                  # head frame is the rest frame: seg0 moves
        tool = crop(W1.transform(T[1][:3, :]), hb[0] - 1.0, hb[1] + 1.0)
        if tool.num_tri(): Wh = _force(Wh - tool)
    v = v0 - float(Wh.volume())
    if v <= 1e-6: return 0.0
    Wh, _ = _largest(Wh); parts[0] = M.from_manifold(Wh)
    return v


class MeshError(ValueError):
    """A part came out of the build invalid (not watertight, several bodies, non-finite). The site refuses the build."""


DEBRIS_VOL = M.SLIVER_MM3   # model mm3 (2.0): a body smaller than this is boolean debris, not anatomy -- mesh.py's own threshold, so the
                            # end-of-build clean drops exactly what the per-step _force used to
DEBRIS_EXT = 0.5     # model mm: or thinner than this on its shortest axis (a two-face sliver)


def clean_parts(parts, plans, min_vol=DEBRIS_VOL, min_ext=DEBRIS_EXT):
    """Drop debris bodies from every part (the booleans after the clearance pass -- ornaments, the middle paste --
    can leave two-face slivers and specks: trilobite_bc19137c56's export carried two). Returns {part index:
    volume dropped}. A part keeps every body that is not debris; the validator then decides whether that is one."""
    dropped = {}
    for k, m in enumerate(parts):
        bits = m.split(only_watertight=False)
        if len(bits) <= 1: continue
        keep = [b for b in bits if abs(b.volume) >= min_vol and b.extents.min() >= min_ext]
        if not keep: keep = [max(bits, key=lambda b: abs(b.volume))]
        if len(keep) < len(bits):
            dropped[k] = float(sum(abs(b.volume) for b in bits) - sum(abs(b.volume) for b in keep))
            parts[k] = keep[0] if len(keep) == 1 else trimesh.util.concatenate(keep)
    return dropped


def validate_parts(parts, plans):
    """Every part: finite, watertight, consistently wound, positive volume, ONE body. Else MeshError naming the part."""
    for (name, *_), m in zip(plans, parts):
        if not np.isfinite(m.vertices).all(): raise MeshError(f"{name}: non-finite vertices")
        n = len(m.split(only_watertight=False))
        if n != 1: raise MeshError(f"{name}: {n} bodies after cleaning (should be one)")
        if not m.is_watertight: raise MeshError(f"{name}: not watertight")
        if not m.is_winding_consistent: raise MeshError(f"{name}: inconsistent winding")
        if m.volume <= 0: raise MeshError(f"{name}: volume {m.volume:.2f} mm3")
        if len(m.faces) > 2_000_000: raise MeshError(f"{name}: {len(m.faces):,} faces (runaway build)")


LAST_DROPPED = {}
LAST_ORNAMENTS = []   # every spine solid the last build placed: dict(part, name, solid, before = the part it was unioned onto, before the union)
LAST_AUDIT = []       # what the spine audit found wrong with them (strings; empty = every spine connected and clear)


def _underside(mesh, x, y):
    """The part's lowest surface at (x, y) (0.0 where it is solid to the bed, nan where the ray misses)."""
    hits = mesh.ray.intersects_location([(x, y, -1e3)], [(0.0, 0.0, 1.0)])[0]
    return float(np.asarray(hits).reshape(-1, 3)[:, 2].min()) if len(hits) else float("nan")


def audit_intact(parts, plans, s=1.0, tol=0.02):
    """Is every spine still WHOLE in the finished part (25 Oct 2026)? The clearances, the middle paste and the head-joint
    relief come after the ornaments and can cut a groove through a spine that sits in a neighbour's sweep (the genal horn,
    25 Oct). A spine missing more than `tol` of its volume and 1 mm3 at print size is reported in LAST_AUDIT."""
    names = [p[0] for p in plans]
    for rec in LAST_ORNAMENTS:
        k, h = rec["part"], rec["solid"]
        try:
            gone = M.difference(h, parts[k]); v = M.volume(gone) if len(gone.faces) else 0.0; tot = M.volume(h)
        except Exception: continue
        if v > tol * tot and v / s ** 3 > 1.0:
            LAST_AUDIT.append(f"{names[k]} {rec['name']}: {100 * v / tot:.0f}% of it cut away after it was placed (a joint clearance or the head relief runs through it: move or shorten it)")


def audit_ornaments(parts, plans, min_buried=0.5):
    """Is every spine of the build connected and clear (24 Oct 2026)? For each solid LAST_ORNAMENTS recorded: (1) its root
    is buried -- it shares at least `min_buried` mm3 with the part it stands on, as that part was before the union;
    (2) nothing of it is in the hollow under its own plate (vertices outside the part yet below the part's top where the
    part exists); (3) it meets no other part at rest. Failures are listed in LAST_AUDIT (and the build's notes)."""
    names = [p[0] for p in plans]
    for rec in LAST_ORNAMENTS:
        k, nm, h, before = rec["part"], rec["name"], rec["solid"], rec["before"]
        where = f"{names[k]} {nm}"
        try:
            inter = M.intersection(h, before); buried = M.volume(inter) if len(inter.faces) else 0.0
        except Exception: buried = float("nan")
        rec["buried"] = buried
        if not buried >= min_buried: LAST_AUDIT.append(f"{where}: root in the air ({buried:.1f} mm3 inside its part)")
        V = h.vertices; out = ~before.contains(V) if nm != "dome" else np.zeros(len(V), bool)   # 9 Nov 2026: not for a dome -- it is seated by
        # construction (base 1 mm under the lowest surface of its footprint, cut at the bed), and trimesh's ray test of its
        # 2.5k points against a 170k-face head asked for 6 GB and took the server down
        if out.any():
            tops = _tops(before, V[out, 0], V[out, 1]); low = V[out][np.isfinite(tops) & (V[out, 2] < tops - 0.3)]
            if len(low):                                                     # outside the part yet below its top: beside it (fine), under its plate, or under the bed
                under = np.array([_underside(before, p_[0], p_[1]) for p_ in low])
                hol = (under > 0.1) & (low[:, 2] < under - 0.1); bed = low[:, 2] < -0.1
                if hol.any(): LAST_AUDIT.append(f"{where}: {int(hol.sum())} points in the hollow under its plate, {float(np.max(under[hol] - low[hol, 2])):.1f} mm under it")
                if bed.any(): LAST_AUDIT.append(f"{where}: {int(bed.sum())} points below the bed, {float(-low[bed, 2].min()):.2f} mm")
        lo, hi = h.bounds
        for j, m in enumerate(parts):
            if j == k: continue
            b0, b1 = m.bounds
            if (hi < b0).any() or (lo > b1).any(): continue
            try:
                x = M.intersection(h, m); v = M.volume(x) if len(x.faces) else 0.0
            except Exception: v = 0.0
            if v > 0.5: LAST_AUDIT.append(f"{where}: into {names[j]} at rest by {v:.0f} mm3")
LAST_REPEATS = {}    # {part index: the part it was copied from} in the last build

# progress (11 Oct 2026): the site's loading count. _build reports (done, total) in PARTS, total = the number of
# pieces (head + the printed body pieces + tail); a part counts as built in thirds: drawn (build_part), cleared
# (the front cutter and the neighbour clearances), finished (ornaments and the middle paste). Set to a callable.
PROGRESS_HOOK = None
# live snapshots (10 Dec 2026, the /grow page): the build hands out each piece as it really stands at a stage, so a viewer
# can grow the animal while it is built. SNAPSHOT_HOOK(event, k, n, info) with event "plan" (info = {"offsets": every
# part's offset y in model mm, "s": model units per print mm}; sent first), "head" (the head, as built), "drawn" (part k
# as first drawn, before its cuts: what the page's sketch is made from), "cut" (part k through its front cutter; the tail goes first, as a
# trilobite's tail forms before its thorax), "joint" (part k cleared against the part ahead) and "done". For "head",
# "drawn" and "cut" info is a callable giving the piece as a trimesh in model units (only called when a hook is set).
SNAPSHOT_HOOK = None
def _snap(event, k, n, info=None):
    if SNAPSHOT_HOOK is None: return
    try: SNAPSHOT_HOOK(event, k, n, info)
    except Exception as ex: print("[snapshot]", event, k, str(ex)[:160], flush=True)

def _progress(stage, k, n):
    """stage 0..2 complete for parts 0..k-1 of n -> done parts"""
    if PROGRESS_HOOK is None: return
    try: PROGRESS_HOOK(int((stage * n + k) / 3), n)
    except Exception: pass


def dilate(m, gx, gy, gz):
    """m (trimesh or Manifold) grown by gx, gy sideways and gz downward (the union of shifted copies): what a
    neighbour keeps clear of."""
    sh = [(0, 0, 0), (gx, 0, 0), (-gx, 0, 0), (0, gy, 0), (0, -gy, 0), (0, 0, -gz)]
    man = m if isinstance(m, Manifold) else M.to_manifold(m)
    return Manifold.batch_boolean([man.translate(t) for t in sh], OpType.Add)


def crop(m, lo, hi):
    """m (trimesh or Manifold) cut to the box [lo, hi] (model mm): the part of a neighbour that can reach another
    part. 11 Oct 2026: the clearances subtracted the WHOLE neighbour (the head: 194k faces, dilated six-fold) from
    every part; cropped to the other part's reach the result is identical and the booleans a fraction of the size."""
    man = m if isinstance(m, Manifold) else M.to_manifold(m)
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    return _force(man ^ M.to_manifold(M.box(*(hi - lo), at=tuple(lo), align=("min", "min", "min"))))


def pose(PV, angles):
    """Rest -> posed transform of every part, each joint curled by its angle about its pivot (the part behind down)."""
    T = [np.eye(4)]
    for (yc, zc), a in zip(PV, angles):
        T.append(T[-1] @ trimesh.transformations.rotation_matrix(math.radians(-a), (1, 0, 0), (0, yc, zc)))
    return T


def enrol_check(parts, plans, PV, s=1.0, target=180.0, tol_mm3=0.5):
    """Does the animal ENROL without its pieces overlapping (25 Oct 2026)? The Esteve profile (kinematics.angles, the head
    joint most) scaled to `target` degrees in all -- the tail tucked under the head. Returns (degrees reached, collisions at
    the target as [(a, b, mm3)]): the target if clean, else the most closed collision-free pose (bisection)."""
    import kinematics as KIN
    n = len(PV); W0 = [M.to_manifold(p) for p in parts]
    def hits(ang):
        T = pose(PV, list(ang)); W = [W0[k].transform(T[k][:3, :]) for k in range(len(parts))]; out = []
        for k in range(len(parts)):
            for j in range(k + 1, len(parts)):
                v = float((W[k] ^ W[j]).volume())
                if v > tol_mm3 * s ** 3: out.append((plans[k][0], plans[j][0], round(v / s ** 3, 1)))
        return out
    ang = KIN.angles(n, KIN.HEAD_DEG * target / KIN.total(n, KIN.HEAD_DEG)); bad = hits(ang)
    if not bad: return target, []
    lo, hi = 0.0, 1.0
    for _ in range(8):
        mid = 0.5 * (lo + hi); (lo, hi) = (mid, hi) if not hits([mid * a for a in ang]) else (lo, mid)
    return lo * target, bad


def curl_check(parts, PV, angles):
    """Largest overlap between any part and its two neighbours behind, every joint curled by each angle, mm^3."""
    out = []
    W = [M.to_manifold(p) for p in parts]
    for a in angles:
        T = pose(PV, [a] * len(PV)); worst = 0.0
        for k in range(len(parts)):
            for j in range(k + 1, len(parts) if k == 0 else min(len(parts), k + 3)):
                R = np.linalg.inv(T[k]) @ T[j]                              # part j in part k's rest frame
                worst = max(worst, float((W[k] ^ M.to_manifold(parts[j].copy().apply_transform(R))).volume()))
        out.append((a, round(worst, 3)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out", nargs="?", default="out"); ap.add_argument("--preset", default=None)
    ap.add_argument("--head", default="isopod", choices=("generator", "isopod"))
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    P = schema.preset(A.preset) if A.preset else schema.defaults()
    parts, plans, PV, K = build(P, A.head)
    for (name, *_), p in zip(plans, parts):
        nb = len(p.split(only_watertight=False))
        print(f"{name}: {len(p.faces)} faces, watertight {p.is_watertight}, pieces {nb}")
    print("curl check (angle, worst overlap mm3):", curl_check(parts, PV, [0.0, 10.0, 20.0, CURL]))
    whole = trimesh.util.concatenate(parts); whole.apply_scale(1.0 / K["s"])
    name = "iso_body.stl" if A.head == "generator" else f"iso_body_{A.head}_head.stl"
    whole.export(os.path.join(A.out, name)); print(os.path.join(A.out, name), whole.bounds.round(1).tolist())
