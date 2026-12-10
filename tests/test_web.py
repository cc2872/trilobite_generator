"""tests/test_web.py — the Flask API on the mesh builder: schema/cells, presets, build (+cache, GLB), measure."""
import schema
import os, sys, json, time
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "web"))
pytest.importorskip("flask")
import app as A

@pytest.fixture(scope="module")
def c(): return A.app.test_client()

def test_schema_endpoint(c):
    s = c.get("/api/schema").get_json()
    assert s["version"] == schema.SCHEMA_VERSION and s["instrument"] == "2.1" and len(s["params"]) == len(schema.PARAMS)
    assert set(s["cells"]) == {"frame", "b1", "a1", "b2", "a2", "b3", "a3", "ruler"}

def test_preset_and_index(c):
    assert c.get("/").status_code == 200
    assert c.get("/api/preset/nope").status_code == 404
    P = c.get("/api/preset/proetida").get_json(); assert len(P) == len(schema.PARAMS)

def test_build_caches_and_serves_glb(c):
    # the classic (pin) build: fast, with the pin's hinge kinematics. (The default joint is now the isopod model,
    # whose build is minutes long and ships {names, pivots} kinematics — not what this classic test exercises.)
    P = c.get("/api/preset/proetida").get_json(); P["segCount"] = 4
    m = c.post("/api/build", json={"P": P, "joint": "pin"}).get_json()
    assert len(m["parts"]) == 6 and all(p.get("bodies") == 1 for p in m["parts"]) and m["print"]["print_valid"] in (True, False)
    assert c.post("/api/build", json={"P": P, "joint": "pin"}).get_json()["key"] == m["key"]
    g = c.get(m["parts"][1]["url"]); assert g.status_code == 200 and len(g.data) > 10000
    assert set(m["kinematics"]) == {"hinge_z", "offsets", "names"} and len(m["kinematics"]["offsets"]) == 5

@pytest.mark.slow
def test_measure_endpoint(c):
    P = c.get("/api/preset/proetida").get_json(); P["segCount"] = 4
    r = c.post("/api/measure", json={"P": P}).get_json()
    assert r["instrument"] == "2.1" and r["limited_by"] in ("closed", "anatomy", "bound", "invalid") and "kinematics" in r


def test_head_styles_endpoint_and_keys(c):
    """3 Oct 2026: the head-type picker. The list leads with the crescent; a style has its own cache key; an unknown
    name falls back to the crescent's key (never a failed build)."""
    L = c.get("/api/head_styles").get_json(); names = [h["name"] for h in L]
    assert names[:2] == ["plain", "crescent"] and {"harpes", "phacops", "agnostus", "cryptolithus"} <= set(names)
    for h in L:
        for k in h["params"]: assert k in schema.BY_KEY, (h["name"], k)       # a style only sets real parameters
    P = schema.coerce(c.get("/api/preset/proetida").get_json())
    k0 = A._iso_key(P, None)                                                     # None = the default head ('diagram', 25 Oct 2026)
    assert A._iso_key(P, "crescent") == A._iso_key(P, "no-such-head")            # the crescent, and an unknown name falls back to it
    assert A._iso_key(P, "diagram") == k0                                        # None resolves to the default style's own key
    assert A._iso_key(P, "harpes") != k0 and A._iso_key(P, "harpes") != A._iso_key(P, "phacops")

@pytest.mark.slow
def test_build_with_a_head_style(c):
    P = c.get("/api/preset/proetida?raw=1").get_json(); P["segCount"] = 4
    m = c.post("/api/build", json={"P": P, "joint": "isopod", "head": "phacops"}).get_json()
    assert m["head"] == "phacops" and len(m["parts"]) == 6 and all(p["bodies"] == 1 and p["watertight"] for p in m["parts"])


def test_download_runs_clearance_cut_coupon_and_refuses_on_failure(c, monkeypatch):
    """8 Dec 2026: the joint-clearance cut is deferred to the download. It must run there (cached, gap checks folded into
    the badge), the coupon must be cut from the SAME cleared pieces, and a failed cut must REFUSE -- never ship a welded print."""
    P = c.get("/api/preset/proetida?raw=1").get_json(); P["segCount"] = 4
    m = c.post("/api/build", json={"P": P, "joint": "isopod"}).get_json()
    key = m["key"]; folder = os.path.join(A.CACHE, key)
    if m["print"].get("clearance_ran"):                                          # a stale cut from an earlier run of this test: start clean
        import shutil; shutil.rmtree(folder, ignore_errors=True)
        m = c.post("/api/build", json={"P": P, "joint": "isopod"}).get_json(); assert m["key"] == key
    names = [p["name"] for p in m["parts"] if "error" not in p]
    # at build time the cut has NOT run: the badge says so, not that it passed the gap checks
    assert not m["print"].get("clearance_ran") and any("downloaded" in n or "download the STL" in n for n in m["print"]["notes"])

    # refuse FIRST, while nothing is cached: a failing cut must 500 (never ship an un-cut, welded print), for stl and coupon both
    import clearance as CL
    def boom(*a, **k): raise RuntimeError("clearance exploded")
    monkeypatch.setattr(CL, "open_tight", boom)
    r = c.get(f"/api/stl/{key}"); assert r.status_code == 500 and "welded" in r.get_json()["error"]
    r = c.get(f"/api/coupon/{key}"); assert r.status_code == 500
    assert not os.path.exists(os.path.join(folder, "flat.stl")) and not os.path.exists(os.path.join(folder, "cleared.json"))
    monkeypatch.undo()                                                       # restore the real open_tight

    # prepare runs the real cut behind the keepalive; the cleared pieces + report land on disk and the manifest is updated
    r = c.get(f"/api/stl/{key}/prepare"); assert r.status_code == 200 and r.get_json()["ready"] is True
    assert all(os.path.exists(os.path.join(folder, n + ".cut.stl")) for n in names)
    assert os.path.exists(os.path.join(folder, "cleared.json"))
    man2 = json.load(open(os.path.join(folder, "manifest.json")))
    assert man2["print"]["clearance_ran"] is True and "min_gap_mm" in man2["print"]

    # the download STL and the coupon both serve, from the cleared pieces
    r = c.get(f"/api/stl/{key}"); assert r.status_code == 200 and len(r.data) > 0
    r = c.get(f"/api/coupon/{key}"); assert r.status_code == 200 and len(r.data) > 0

    # gzip the download when the client accepts it (browsers do); serve raw STL otherwise -- and the gzip inflates to the same bytes
    import gzip as _gz
    rg = c.get(f"/api/stl/{key}", headers={"Accept-Encoding": "gzip"})
    rr = c.get(f"/api/stl/{key}", headers={"Accept-Encoding": "identity"})
    assert rg.headers.get("Content-Encoding") == "gzip" and "Content-Encoding" not in rr.headers
    assert len(rg.data) < len(rr.data) and _gz.decompress(rg.data) == rr.data


def test_prism_data_and_buildable_region(c):
    """10 Dec 2026: the prism page draws the measured buildable region (scripts/buildable.py) and clips to the schema's
    physical limits (domain), not the old sampled box (bounds)."""
    import schema
    d = json.load(open(os.path.join(A.ROOT, "web", "static", "prism", "prism.json")))
    assert d["schema"] == schema.SCHEMA_VERSION and set(d["domain"]) == set(d["bounds"])
    assert d["domain"]["cephFrac"][1] > d["bounds"]["cephFrac"][1]                      # unclamped (fd5c243)
    b = json.load(open(os.path.join(A.ROOT, "web", "static", "prism", "buildable.json")))
    assert b["model"] == "pin" and [p["n"] for p in b["plates"]] == [3, 10, 20]
    for p in b["plates"]:
        assert len(p["plans"]) == {3: 55, 10: 210, 20: 55}[p["n"]]
        assert all(q["status"] in ("sound", "longer", "fail", "notail") and 0 <= q["dist"] <= b["dist_cap"] for q in p["plans"])
    assert sum(q["status"] in ("sound", "longer") for p in b["plates"] for q in p["plans"]) > 200   # most of the triangle builds
    html = c.get("/prism").get_data(as_text=True)
    assert "buildable.json" in html and "/generator\">generator" not in html                   # the old panel is not linked
    assert "/studio?preset=" in c.get("/tree").get_data(as_text=True)                          # Open goes to the studio
