"""6 Dec 2026: the rear joint face of a print part is one plane (body.WALL_SNAP), and the head's vault can fall to the rim
along its rear margin (shaped_head rear_fall). Both from marks Claire made on the bench: the striped wall under a
segment's plate, and the agnostid head's flank cut off as a wall. Fast checks only (two parts, no whole build)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "isopod_model"), os.path.join(ROOT, "web")]
os.environ.setdefault("TRILO_RECORD", "0")


def _step_face_on_plane(snap, k=3):
    """The share (by area) of part k's solid-to-plate step that lies on the rear joint plane, over the middle 60 % of its width."""
    import schema, body as B
    from joints import ball as BALL
    P = schema.preset("textured"); plans = B.placed_plans(P); J = BALL.geometry(P)[0]; K = B.iso_kit(P); PV = B.pivots(plans, J, K)
    yr = plans[k + 1][3] - 0.5 * J["gap_axial"]
    B._OR.set_from(P); keep = B.WALL_SNAP; B.WALL_SNAP = snap
    try: m = B.build_part(k, plans, P, J, PV, strip_w=K["w"])
    finally: B.WALL_SNAP = keep
    tri = m.triangles; half = float(np.abs(m.vertices[:, 0]).max()); ar = m.area_faces
    step = (m.face_normals[:, 1] > 0.3) & (tri[:, :, 2].min(1) < 1e-6) & (np.ptp(tri[:, :, 2], axis=1) > 0.3) & (np.abs(tri[:, :, 0]).max(1) < 0.6 * half)
    assert step.sum() > 20 and m.is_watertight and len(m.split(only_watertight=False)) == 1   # the face is there to be measured, on one closed body
    on = step & (np.abs(tri[:, :, 1] - yr) < 1e-6).all(1)
    return float(ar[on].sum() / ar[step].sum())


def test_rear_joint_face_is_one_plane():
    assert _step_face_on_plane(True) > 0.999                                    # cut on the plane (body._plate_cutter)
    assert _step_face_on_plane(False) < 0.1                                     # as built before: between two rows, column by column


def test_snap_rows_runs_either_way_and_leaves_short_columns():
    import body as B
    y = np.linspace(0, 10, 21)[:, None] + np.array([0.0, 0.13, 0.31])[None, :]   # three columns out of phase with the plane
    out = B._snap_rows(y, 4.2)
    for c in range(3):
        assert np.sum(np.isclose(out[:, c], 4.2)) == 1 and np.sum(np.isclose(out[:, c], 4.22)) == 1
    back = B._snap_rows(y[::-1], 4.2)                                           # the same grid, rows rear to front
    assert np.allclose(back[::-1], out)
    assert np.array_equal(B._snap_rows(y, 9.9), y)                              # the plane in the last two rows: left alone
    assert np.array_equal(B._snap_rows(y, 4.2, cols=[False] * 3), y)


def test_rear_fall_off_is_the_head_as_built_and_on_lowers_only_the_exposed_flank():
    import shaped_head as SH
    from anatomy import head_crescent as HC
    import app as A
    R = A._drawing_resolve("agnostida", A._preset_record("agnostida")[1]["drawing"]); o = R["outline"]; face = R["face"]   # the agnostid as drawn: a head half again as wide as its thorax
    a = SH.Shape(dict(o, rear_fall=0.0)); b = SH.Shape(dict(o, rear_fall=0.5)); assert a.T_fall is None and b.T_fall is not None
    gx, gy = np.meshgrid(np.linspace(0, HC.RO, 60), np.linspace(-a.L1, 0, 80))
    yf, yr = a.edges(gx); inside = (gy >= yf) & (gy <= yr)
    za = a.z(gx, gy, face); zb = b.z(gx, gy, face)
    assert (zb <= za + 1e-9)[inside].all()                                      # it only ever lowers the surface
    over_thorax = inside & (gx < a.fall_from - 0.15 * HC.RO)
    assert np.allclose(za[over_thorax], zb[over_thorax])                        # nothing changes where the thorax lies behind
    assert (za - zb)[inside].max() > 1.0                                        # and the flank does come down
