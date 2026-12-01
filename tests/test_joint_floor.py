"""27 Nov 2026: joints big enough to print loose (body.KIT_SAFE) and no two pieces closer than the joint's own gap
(isopod_model/clearance.py). Claire's prints: the harpetid at 0.35 x the isopod's kit came off the bed fused, its head
welded to the first segment; the ptychopariid at 0.50 moves. Fast checks only (no build)."""
import os, sys
import numpy as np, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "isopod_model"), os.path.join(ROOT, "web")]
os.environ.setdefault("TRILO_RECORD", "0")


def _drawing(name):
    import app as A
    R = A._drawing_resolve(name, A._preset_record(name)[1]["drawing"])
    return R["P"], (R["body"] or {})


def test_level_lens_raises_the_short_rows_and_keeps_the_sum():
    import body as B
    assert B.level_lens([6, 6, 6], 5) is None                                   # nothing short: nothing to do
    L = [7.7, 7.0, 6.0, 5.0, 4.2]; new = B.level_lens(L, 5.5)
    assert sum(new) == pytest.approx(sum(L)) and min(new) == pytest.approx(5.5)
    assert new[0] > new[1] > 5.5 and new[2:] == pytest.approx([5.5] * 3)          # the taper survives where there is room for it
    eq = B.level_lens(L, 9.0)                                                   # even equal rows fall short: all equal is the most the shortest gets
    assert eq == pytest.approx([sum(L) / 5] * 5) and B.level_lens(eq, 9.0) is None


def test_with_lens_writes_edits_or_the_list():
    import body as B
    rows = [dict(len=5.0, kind="thorax"), dict(len=4.0, kind="thorax"), dict(len=2.0, kind="pyg")]
    a = B.with_lens({"rows": {"0": {"width": 20}}}, rows, [4.5, 4.5])
    assert a["rows"] == {"0": {"width": 20, "len": 4.5}, "1": {"len": 4.5}}
    b = B.with_lens({"list": rows}, rows, [4.5, 4.5])
    assert [r["len"] for r in b["list"]] == [4.5, 4.5, 2.0] and rows[0]["len"] == 5.0   # the caller's list is not edited


def test_the_harpetid_gets_joints_that_print_loose_at_the_same_size():
    """Its drawing's rows shorten to the rear; as built on 26 Nov the last one set the whole animal's kit at 0.35."""
    import body as B, rows as RW
    P, spec = _drawing("harpetida"); R0 = RW.plans(P, spec, strict=False)
    E18 = 510.0                                                                  # its longest side at the isopod's pitch (tests/test_hand_size.py)
    before = B.hand_kit(B.hand_ratio(E18, B.kit_fit18(R0["rows"])), B.kit_fit18(R0["rows"]), P["jointScale"])
    JP = B.joint_plan(P, spec, R0, E18); ratio = B.hand_ratio(JP["E18"], JP["fit"], JP["hand"]); after = B.hand_kit(ratio, JP["fit"], P["jointScale"])
    assert before < 0.40 and after >= B.KIT_SAFE - 0.01
    assert JP["hand"] == B.HAND_MM and JP["E18"] * ratio == pytest.approx(B.HAND_MM)        # the same print size
    lv = JP["levelled"]; assert sum(lv["after"]) == pytest.approx(sum(lv["before"]), abs=0.02) and len(lv["after"]) == len(lv["before"]) == 14
    R1 = RW.plans(P, JP["rows"], strict=False)
    assert len(R1["parts"]) == len(R0["parts"]) and R1["length"] == pytest.approx(R0["length"], abs=0.05)   # every segment still its own piece, the body as long


def test_an_animal_with_room_is_left_alone():
    import body as B, rows as RW
    P, spec = _drawing("asaphida") if os.path.exists(os.path.join(ROOT, "presets", "asaphida.json")) else (None, None)
    R0 = RW.plans(P, spec, strict=False); JP = B.joint_plan(P, spec, R0, 367.0)
    assert JP["levelled"] is None and JP["rows"] is spec and JP["hand"] == B.HAND_MM


def test_equal_short_rows_grow_the_print_up_to_the_bed():
    import body as B, rows as RW, schema
    P = schema.coerce(dict(schema.preset("textured"), segCount=16)); R0 = RW.plans(P, {}, strict=False)
    fit = B.kit_fit18(R0["rows"]); E18 = B.HAND_MM * fit / 0.47                     # at hand size the kit would be 0.47
    JP = B.joint_plan(P, {}, R0, E18)
    assert JP["levelled"] is None and JP["hand"] == pytest.approx(B.HAND_MM * 0.5 / 0.47) and JP["hand"] <= B.BED_MM
    assert B.joint_plan(P, {}, R0, B.HAND_MM * fit / 0.30)["hand"] == B.BED_MM    # far short: the bed is the limit (and the build says so)


def test_open_tight_cuts_the_giver_back_to_the_gap():
    import trimesh, clearance as CL
    def box(x0, x1): b = trimesh.creation.box(extents=(x1 - x0, 10, 10)); b.apply_translation(((x0 + x1) / 2, 0, 5)); return b
    head, seg0, seg1 = box(0, 10), box(10.02, 20), box(20.3, 30)                 # head / seg0 0.02 apart; seg0 / seg1 0.3 apart
    out, rep = CL.open_tight([head, seg0, seg1], ["head", "seg0", "tail"], 0.12)
    assert [p["gave"] for p in rep["pairs"]] == ["head"] and rep["pairs"][0]["was"] == pytest.approx(0.02, abs=0.005)
    assert rep["min_gap"] >= 0.85 * 0.12 and out[1] is seg0 and out[2] is seg1     # only the giver is rebuilt
    assert out[0].is_watertight and out[0].volume < head.volume and head.volume - out[0].volume < 15.0


def _ball_joint(lip=True):
    """A ball on a stem held in a socket block (two pieces, the ball's piece to the rear): a stand-in for one joint."""
    import trimesh
    U = lambda ms: trimesh.boolean.union(ms, engine="manifold")
    ball = trimesh.creation.icosphere(subdivisions=3, radius=2.0); ball.apply_translation((0, 0, 3))
    stem = trimesh.creation.box(extents=(1.6, 5, 1.6)); stem.apply_translation((0, 3.5, 3))
    rear = trimesh.creation.box(extents=(8, 4, 6)); rear.apply_translation((0, 7.5, 3))
    block = trimesh.creation.box(extents=(8, 6 if lip else 2.6, 6)); block.apply_translation((0, 0 if lip else -1.7, 3))
    hole = trimesh.creation.icosphere(subdivisions=3, radius=2.15); hole.apply_translation((0, 0, 3))
    slot = trimesh.creation.box(extents=(1.9, 4, 1.9)); slot.apply_translation((0, 2.2, 3))
    front = trimesh.boolean.difference([block, U([hole, slot])], engine="manifold")
    return [front, U([ball, stem, rear])]


def test_catches_tells_a_held_ball_from_one_that_slides_out():
    import clearance as CL
    held = CL.catches(_ball_joint(True), [(0.0, 3.0)], 0.5)[0]
    assert held["loose"] == [] and held["free"] is not None and held["catch"] > 0.5
    assert CL.catch_notes([held, held], ["head", "seg0", "tail"]) == []
    out = CL.catches(_ball_joint(False), [(0.0, 3.0)], 0.5)[0]                   # the socket cut away behind the ball's middle: nothing holds it
    assert "back" in out["loose"] and "JOINT J1" in CL.catch_notes([out], ["head", "seg0"])[0]
    weak = dict(held, catch=held["catch"] * 0.3)
    assert "HEAD MAY PULL OFF" in CL.catch_notes([weak, held, held], ["head", "seg0", "seg1", "tail"])[0]


def test_coupon_is_three_closed_pieces_the_width_of_the_kit():
    import trimesh, coupon as CP
    def box(y0, y1, w=80): b = trimesh.creation.box(extents=(w, y1 - y0, 30)); b.apply_translation((0, (y0 + y1) / 2, 15)); return b
    pieces = [box(-100, -0.2, 160), box(0, 8.3), box(8.5, 16.8), box(17, 25.3)]
    cut = CP.coupon(pieces, [(0.0, 3.7), (8.5, 3.7), (17.0, 3.7)], 0.5)
    assert len(cut) == 3 and all(c.is_watertight for c in cut)
    w = trimesh.util.concatenate(cut); assert w.extents[0] == pytest.approx(2 * 10.0, abs=0.01) and w.bounds[0][2] == pytest.approx(0.0, abs=1e-6)
    assert cut[0].bounds[0][1] == pytest.approx(0.0 - 1.6 * 18 * 0.5, abs=0.01)   # only the rear of the head
    with pytest.raises(ValueError): CP.coupon(pieces[:2], [(0.0, 3.7)], 0.5)
