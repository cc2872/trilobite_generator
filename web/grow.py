"""The build as ontogeny (10 Dec 2026): /grow shows an animal growing in 3D while the server really builds it.

The isopod build (isopod_model/body.py) hands out each piece as it stands at a stage through body.SNAPSHOT_HOOK: the
head as soon as it is built, the tail when its front cut is done (it goes first, as a trilobite's pygidium forms before
the thorax), then the thoracic segments one by one, front to back, then each joint as it is cleared. The page lays the
segments in from the front of the tail, the way a meraspid trilobite releases them, and swaps in the finished pieces at
the end. Nothing is staged: every step on the page is a step the build has finished.

A build asked for with "live": <token> (a page-made id) records its events under that token; the page polls
/api/live/<token>?since=<n>. One build runs at a time (app.LOCK), so a page whose build is queued sees no events
until it starts. Snapshots are written beside the build's own files as live_<nn>_<part>.stl (print mm) and served
by /files like the rest; they go with the cache folder when it is evicted."""
import os, re, json, time, threading, queue
import numpy as np

LIVE = {}                 # token -> {"key", "events": [...], "t0", "done"}
_LOCK = threading.Lock()
_TOKEN = re.compile(r"[A-Za-z0-9_-]{6,40}")
KEEP = 30                 # tokens remembered (oldest dropped)

def valid(token): return isinstance(token, str) and bool(_TOKEN.fullmatch(token))

def start(token, key):
    with _LOCK:
        LIVE[token] = dict(key=key, events=[], t0=time.time(), done=False)
        for t in sorted(LIVE, key=lambda t: LIVE[t]["t0"])[:-KEEP]: LIVE.pop(t, None)

def event(token, ev, **kw):
    with _LOCK:
        rec = LIVE.get(token)
        if rec is None: return
        rec["events"].append(dict(seq=len(rec["events"]), ev=ev, t=round(time.time() - rec["t0"], 2), **kw))
        if ev in ("done", "error", "cached"): rec["done"] = True

# ---- the sketch: each piece drawn as the blueprint plan draws it -- its plan outline and its height contours (horizontal
# sections every DZ mm), the lines a part ahead covers taken out (a segment's plate lies over the next one's front lip).
# Made from the piece as first drawn, before the slow cuts, so the page can draw the whole animal while it is cut.
DZ = 2.2                  # mm between contours (the blueprint card's 14 levels over a ~30 mm tall animal)

def sketch(m, cover=None):
    """m: a piece (trimesh, print mm, z up from the bed) -> (footprint polygon, {"outline": [[x, y]...]...,
    "contours": [[z, [[x, y]...]]...], "foot": the footprint's outer ring}), lines under `cover` (a polygon) removed."""
    from shapely.geometry import Polygon, LineString, MultiLineString
    from shapely.ops import unary_union
    z1 = float(m.bounds[1][2]); lv = np.arange(0.35, z1 - 0.15, DZ)
    secs, polys = [], []
    for z in lv:
        try: sec = m.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1])
        except Exception: sec = None
        if sec is None: continue
        for e in sec.entities:
            xy = sec.vertices[e.points][:, :2]
            if len(xy) < 3: continue
            secs.append((float(z), xy))
            if len(xy) > 3:
                try: polys.append(Polygon(xy).buffer(0))
                except Exception: pass
    foot = unary_union(polys).buffer(0.25).buffer(-0.25) if polys else Polygon()
    def lines(g):
        if g.is_empty: return []
        gs = g.geoms if hasattr(g, "geoms") else [g]
        return [np.round(np.asarray(x.coords)[:, :2], 2).tolist() for x in gs if x.geom_type == "LineString" and x.length > 0.6]
    def clip(xy):
        ln = LineString(xy).simplify(0.08)
        if cover is not None and not cover.is_empty: ln = ln.difference(cover)
        return lines(ln)
    rings = []
    for pg in (foot.geoms if hasattr(foot, "geoms") else [foot]):
        if pg.is_empty: continue
        rings.append(pg.exterior.coords); rings += [r.coords for r in pg.interiors]
    out = dict(outline=[l for r in rings for l in clip(np.asarray(r))],
               contours=[[round(z, 2), l] for z, xy in secs[1:] if z > lv[0] + 1e-6 for l in clip(xy)],
               foot=[np.round(np.asarray(pg.exterior.simplify(0.3).coords)[:, :2], 2).tolist() for pg in (foot.geoms if hasattr(foot, "geoms") else [foot]) if not pg.is_empty])
    return foot, out

def sketch_all(meshes, names):
    """Every piece's sketch, each with the pieces ahead of it as its cover (the tail is left whole: the page covers it
    with whatever stands ahead of it at the moment)."""
    from shapely.ops import unary_union
    feet, out = [], {}
    for k, (nm, m) in enumerate(zip(names, meshes)):
        cover = unary_union(feet) if (feet and nm != "tail") else None
        f, sk = sketch(m, cover); feet.append(f); out[nm] = sk
    return out

def part_name(k, n): return "head" if k == 0 else ("tail" if k == n - 1 else f"seg{k - 1}")

def hook(token, folder, key):
    """A body.SNAPSHOT_HOOK writing each snapshot to the build's folder (print mm) and logging the event. The sketches
    are drawn in a thread of their own, in part order, while the build goes on (most of it in forked cutter workers)."""
    st = dict(s=1.0, feet=[], sk={})
    jobs = queue.Queue()
    def sketcher():
        from shapely.ops import unary_union
        while True:
            j = jobs.get()
            if j is None: break
            k, n, name, m = j
            try:
                cover = unary_union(st["feet"]) if (st["feet"] and name != "tail") else None
                f, sk = sketch(m, cover); st["feet"].append(f); st["sk"][name] = sk
                event(token, "sketch", k=k, name=name, n=n, **sk)
                if len(st["sk"]) == n:
                    try: json.dump(st["sk"], open(os.path.join(folder, "sketch.json"), "w"))
                    except Exception: pass
            except Exception as ex: print("[grow] sketch", name, str(ex)[:160], flush=True)
    threading.Thread(target=sketcher, daemon=True).start()
    def h(ev, k, n, info):
        if ev in ("head", "drawn"):
            m = info().copy(); m.apply_scale(1.0 / st["s"]); jobs.put((k, n, part_name(k, n), m))
            if ev == "drawn":
                if k == n - 1: jobs.put(None)
                return
        if ev == "plan":
            st["s"] = float(info["s"])
            event(token, "plan", n=n, names=[part_name(i, n) for i in range(n)], offsets=[round(o / st["s"], 3) for o in info["offsets"]])
        elif ev in ("head", "cut"):
            m = info().copy(); m.apply_scale(1.0 / st["s"])
            name = part_name(k, n); fn = f"live_{k:02d}_{name}.stl"
            tmp = os.path.join(folder, fn + ".part"); m.export(tmp, file_type="stl"); os.replace(tmp, os.path.join(folder, fn))
            event(token, ev, k=k, name=name, n=n, stl=f"/files/{key}/{fn}")
        elif ev == "joint":
            event(token, "joint", k=k, name=part_name(k, n), n=n)
    return h

def make_blueprint(app, ROOT, PROGRESS, CACHE, on_poll=None):
    from flask import Blueprint, jsonify, request, send_file
    bp = Blueprint("grow", __name__)

    @bp.get("/grow")
    def grow_page(): return send_file(os.path.join(ROOT, "web", "grow.html"))

    @bp.get("/api/grow/sketch/<key>")
    def api_sketch(key):
        """A cached build's sketch (made from its finished pieces the first time, then kept beside them)."""
        if not re.fullmatch(r"[0-9a-f]{10}(-[A-Za-z0-9.]+)*", key): return jsonify(error="no such build"), 404
        folder = os.path.join(CACHE, key); f = os.path.join(folder, "sketch.json"); man = os.path.join(folder, "manifest.json")
        if not os.path.exists(man): return jsonify(error="no such build"), 404
        if not os.path.exists(f):
            import trimesh
            parts = [p for p in json.load(open(man)).get("parts", []) if "error" not in p]
            meshes = [trimesh.load(os.path.join(folder, p["name"] + ".stl")) for p in parts]
            sk = sketch_all(meshes, [p["name"] for p in parts]); tmp = f + ".part"; json.dump(sk, open(tmp, "w")); os.replace(tmp, f)
        return send_file(f, mimetype="application/json")

    @bp.get("/api/live/<token>")
    def api_live(token):
        if not valid(token): return jsonify(error="bad token"), 400
        since = request.args.get("since", 0, type=int)
        with _LOCK:
            rec = LIVE.get(token)
            if rec is None: return jsonify(started=False, events=[], progress=dict(PROGRESS))
            key = rec["key"]; done = rec["done"]; elapsed = round(time.time() - rec["t0"], 1); events = rec["events"][since:]
        if on_poll and not done:
            try: on_poll(key)                                    # tell the build manager this build is still being watched (so its reaper doesn't cancel it)
            except Exception: pass
        return jsonify(started=True, key=key, done=done, elapsed=elapsed, events=events, progress=dict(PROGRESS))
    return bp
