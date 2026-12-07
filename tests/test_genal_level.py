"""7 Dec 2026: a genal spine's root as one surface (outline genal_one) and a level corner (genal_flat). From mark 3 on the
bench: the spine stood on the head's corner as a box, with the border's roll poking out round it, and rose above the border
it leaves. Both keys default to the head as built, and a spine moved along the margin (genal_at) is left alone."""
import os, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "isopod_model"), os.path.join(ROOT, "web")]
os.environ.setdefault("TRILO_RECORD", "0")


def _head(name, **keys):
    """One preset's shaped head alone, as the preview build makes it, with outline keys overridden: (mesh, plan S, y offset, face)."""
    import app as A
    B = A._isopod_body(); c = {}; orig = B._build
    def capture(P, head, face, outline, plans, J, K, PV, shell=False, term_spine=0.0):
        c.update(P=P, face=face, outline=outline, plans=list(plans), J=dict(J), K=K, PV=list(PV)); raise KeyboardInterrupt
    B._build = capture; req = A._drawing_request(name, {})
    try: A._build_isopod(req["P"], tempfile.mkdtemp(prefix="tg_"), req["head"], req["body"], preview=True)
    except KeyboardInterrupt: pass
    finally: B._build = orig
    plans = list(c["plans"]); m = B.shaped_head(c["P"], plans, c["PV"], c["K"], c["J"], dict(c["outline"] or {}, **keys), c["face"])
    return m, plans[0][2], plans[0][3], c["face"]


def _top(m, X, Y):
    """The mesh's top surface (model mm) over plan points."""
    o = np.c_[X, Y, np.full(len(X), 1e3)]; loc, ri, _ = m.ray.intersects_location(o, np.tile((0, 0, -1.0), (len(o), 1)), multiple_hits=True)
    h = np.full(len(X), -1.0); np.maximum.at(h, ri, loc[:, 2]); return h


def test_a_level_corner_and_its_spine_are_one_height():
    import shaped_head as SH
    m, S, off, face = _head("corynexochida")                                    # the preset carries genal_one 1, genal_flat 0.43
    sh = S["shape"]; p = sh.piece; assert sh.o["genal_one"] > 0.5 and sh.o["genal_flat"] > 0 and sh.corner_horn and sh.clear_root
    assert m.is_watertight and len(m.split(only_watertight=False)) == 1
    k, kz, flap = S["scale"], S["kz"], S["flap"]; e_ = 0.6 * float(SH.HC.face_of(face).get("rim", SH.HC.RIM))
    level = kz * (e_ + sh.level(face))                 # the height everything should be at, model mm
    sk = np.asarray(p.skeleton, float); cum = np.r_[0, np.cumsum(np.hypot(*np.diff(sk, axis=0).T))]
    on_spine = np.array([[np.interp(s * p.W, cum, sk[:, 0]), np.interp(s * p.W, cum, sk[:, 1])] for s in (0.3, 1.0, 2.0, 4.0)])
    lp = sh.lead_path(); la = np.r_[0, np.cumsum(np.hypot(*np.diff(lp, axis=0).T))]
    on_head = np.array([[np.interp(la[-1] - s * p.W, la, lp[:, 0]), np.interp(la[-1] - s * p.W, la, lp[:, 1])] for s in (0.3, 1.0, 2.0)])
    q = np.vstack([on_head, on_spine]); h = _top(m, k * q[:, 0], flap + k * q[:, 1] + off)
    assert np.abs(h - level).max() < 0.08, (h, level)                           # the corner, the root and the spine: one flat height (0.04 mm of skin)


def test_genal_one_without_the_level_keeps_the_spines_height_and_clears_the_root():
    a, S, off, face = _head("corynexochida", genal_one=0, genal_flat=0)        # as built
    b, S2, _, _ = _head("corynexochida", genal_one=1, genal_flat=0)
    assert b.is_watertight and len(b.split(only_watertight=False)) == 1
    p = S["shape"].piece; sk = np.asarray(p.skeleton, float); k, flap = S["scale"], S["flap"]
    mid = sk[len(sk) // 2]; X = np.array([k * mid[0]]); Y = np.array([flap + k * mid[1] + off])
    assert abs(_top(a, X, Y)[0] - _top(b, X, Y)[0]) < 0.08                      # halfway along, the spine is the spine as built
    assert abs(a.volume - b.volume) < 0.01 * a.volume                           # and the head is not otherwise rebuilt
    assert not S["shape"].clear_root and S2["shape"].clear_root and S["shape"].ridge_in_plate and not S2["shape"].ridge_in_plate


def test_a_spine_moved_along_the_margin_stays_as_built():
    a, S, _, _ = _head("lichida", genal_one=0, genal_flat=0); b, S2, _, _ = _head("lichida", genal_one=1, genal_flat=0.43)
    assert not S2["shape"].corner_horn and not S2["shape"].clear_root           # its spine is not its genal angle: the keys do nothing
    assert abs(a.volume - b.volume) < 1e-6 * a.volume


def test_a_head_that_stands_over_its_corner_is_left_as_built():
    a, S, _, _ = _head("agnostida", genal_one=0, genal_flat=0); b, S2, _, _ = _head("agnostida", genal_one=1, genal_flat=0.43)
    assert S2["shape"].corner_horn and not S2["shape"].clear_root              # its vault stands over the genal corner: no flat corner to level
    assert abs(a.volume - b.volume) < 1e-6 * a.volume


def test_the_level_lowers_only_the_border_band_and_fades_a_furrow_that_runs_to_the_corner():
    import shaped_head as SH
    # an asaphid's dome stands close to the margin: its foot must not be touched (it was, when the reach was measured from the spine's width)
    _, S, _, face = _head("asaphida"); sh = S["shape"]; p = sh.piece; x0, y0 = map(float, p.root); assert sh.clear_root
    gx, gy = np.meshgrid(np.linspace(x0 - 5 * p.W, x0, 90), np.linspace(y0 - 6 * p.W, y0 - p.W, 110)); yf, yr = sh.edges(gx)
    interior = (gy >= yf) & (gy <= yr) & (sh.fields(gx, gy)["do"] >= 1.5 * sh.border_w(face))
    diff = sh.z(gx, gy, face, ridge=False) - sh.z(gx, gy, face, spine=False)
    assert interior.sum() > 500 and diff[interior].min() > -1e-6
    foot = (gy >= yf) & (gy <= yr) & (sh.fields(gx, gy)["do"] >= 1.0 * sh.border_w(face)) & ~interior   # where the dome nears the margin its foot lies
    assert foot.sum() > 100 and diff[foot].min() > -0.03                        # inside the border's band: still not lowered (it was, by 0.14)
    # a proetid's posterior furrow is drawn after the level and runs out to the margin just ahead of the genal angle: by the root it is gone
    _, S, _, face = _head("proetida"); sh = S["shape"]; p = sh.piece; x0, y0 = map(float, p.root); assert sh.clear_root
    e_ = 0.6 * float(SH.HC.face_of(face).get("rim", SH.HC.RIM)); level = e_ + sh.level(face)
    gx, gy = np.meshgrid(np.linspace(x0 - 1.4 * p.W, min(x0 + 0.6 * p.W, SH.RO), 60), np.linspace(y0 - 1.4 * p.W, y0, 60)); yf, yr = sh.edges(gx)
    near = (gy >= yf) & (gy <= yr) & (np.hypot(gx - x0, gy - y0) <= 1.4 * p.W)
    assert (sh.z(gx, gy, face, spine=False)[near] - e_).min() < -0.15           # the furrow is there on the head as built
    assert (sh.z(gx, gy, face, ridge=False)[near] - level).min() > -0.02        # and not in the level corner


def test_a_spine_that_does_not_carry_on_from_the_margin_stays_as_built():
    # genal_angle runs to +-180: swung across the head, the level used to engage and cut a trench under the spine
    a, S, _, _ = _head("phacopida", genal_one=0, genal_flat=0, genal_angle=-95.0); b, S2, _, _ = _head("phacopida", genal_one=1, genal_flat=0.43, genal_angle=-95.0)
    assert S2["shape"].corner_horn and not S2["shape"].spine_leaves() and not S2["shape"].clear_root
    assert abs(a.volume - b.volume) < 1e-6 * a.volume
    _, S3, _, _ = _head("phacopida"); assert S3["shape"].spine_leaves() and S3["shape"].clear_root   # the preset's own spine does carry on


def test_the_level_is_never_below_the_head_where_the_root_sits_nor_above_its_border():
    for name in ("asaphida", "corynexochida", "proetida"):
        _, S, _, face = _head(name); sh = S["shape"]; bh = sh.border_h(face)
        assert sh.clear_root and max(sh.o["genal_flat"] * bh, sh._root_height(face)) - 1e-9 <= sh.level(face) <= bh + 1e-9
