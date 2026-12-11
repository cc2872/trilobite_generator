"""11 Dec 2026: the radius of curvature. The sheet rolls the animal to a radius (blueprint._radius_angles), and a body
carries its radius beside its rows (web/app.py _curl_radius) without the build's cache key seeing it."""
import math, os, sys
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "web")]
import blueprint as BP


def test_even_rows_take_the_same_library_joint():
    piv = [(10.0 * k, 4.0) for k in range(8)]
    r = 5.0 / math.tan(math.radians(9.0)) - 4.0                               # the radius whose joints need exactly 18 degrees
    ex = BP._radius_exact(piv, r); assert all(abs(a - 18.0) < 1e-6 for a in ex)
    assert BP._radius_angles(piv, r) == [18.0] * 8
    assert BP._radius_angles(piv, 1000.0) == [float(min(BP.CURL_LIBRARY))] * 8    # a wide circle: the gentlest joint there is
    assert BP._radius_angles(piv, 1.0) == [float(max(BP.CURL_LIBRARY))] * 8       # a tight one: the joint as built


def test_a_longer_piece_takes_more_of_the_arc():
    piv = [(0.0, 4.0), (10.0, 4.0), (30.0, 4.0), (40.0, 4.0)]                 # the middle piece is twice as long
    ex = BP._radius_exact(piv, 30.0); assert ex[1] == pytest.approx(ex[2]) and ex[1] > ex[0] and ex[2] > ex[3]
    assert ex[1] == pytest.approx(math.degrees(math.atan(5 / 34) + math.atan(10 / 34)))


def test_radius_for_a_total_curl_and_the_labels():
    piv = [(12.0 * k, 5.0) for k in range(12)]
    r = BP._radius_for_total(piv, 270.0); assert sum(BP._radius_exact(piv, r)) == pytest.approx(270.0, abs=1e-3)
    assert BP._joint_label(36.0) == "36P" and BP._joint_label(18.0) == "18T"


def test_the_body_carries_its_radius_and_the_build_key_does_not():
    import app
    assert app._curl_radius({"curl_radius": 26.744}) == 26.74 and app._curl_radius({}) is None and app._curl_radius(None) is None
    with pytest.raises(ValueError): app._curl_radius({"curl_radius": 0.1})
    with pytest.raises(ValueError): app._curl_radius({"curl_radius": "wide"})
    assert "curl_radius" not in app._body_spec({"model": "thorax", "curl_radius": 30.0})
    P = app._studio_params("ptychopariida")
    assert app._iso_key(P, None, {"model": "thorax"}) == app._iso_key(P, None, {"model": "thorax", "curl_radius": 30.0})


def test_the_sheet_gets_the_radius_in_print_mm():
    import app
    P = app._studio_params("ptychopariida"); _ = app._isopod_body(); import rows as RW
    pm = [q[0] for q in RW.diagram(P, {})["pivots"]]; s = 1.25
    built = [[0.4, 4.0]] + [[y * s, 4.0] for y in pm]                             # a build at 1.25 print mm per model mm, the head joint in front
    assert app._radius_print(P, {}, 20.0, built) == pytest.approx(25.0)
    assert app._radius_print(P, {}, None, built) is None and app._radius_print(P, {}, 20.0, built[:3]) is None
