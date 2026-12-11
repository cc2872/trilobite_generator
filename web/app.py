"""
web/app.py — the trilobite site on the mesh builder (prompt 7, 11 Sep 2026). Flask, no OpenCascade.

    python web/app.py            # http://localhost:8765 (PORT env overrides)

Controls are the 3x3 CELLS contract from schema.py (three primary parameters per cell, more one tap deeper), plus the
prong pickers. The viewer loads one GLB per part; hovering a cell highlights its tagma row. "Curl it" runs the
instrument (instrument.read: build at the fixed measurement bevel, probe, measure — ~30 s) and returns the reading and
the hinge kinematics so the browser animates the animal to its stop with the limiting pair flashing.
"""
import os, sys, re, json, glob, time, threading, hashlib, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from flask import Flask, request, jsonify, send_from_directory, send_file
import schema, instrument as I, assemble, joints
from joints import pin as PIN
sys.path.insert(0, os.path.join(ROOT, 'web')); import recorder as RECORDER

# manifold3d is pinned to 3.0.1 (PREREG §9): other versions' booleans shed sliver flakes, pinch thin envelopes to
# non-manifold edges, and spike cylinder seams. A wrong-version image is what shipped the 21 Sep head pinch. Warn
# loudly at startup so a mis-built deploy is visible in the logs instead of silently exporting crumbs.
import importlib.metadata as _md
try: _MANIFOLD_V = _md.version("manifold3d")
except Exception: _MANIFOLD_V = "unknown"
if _MANIFOLD_V != "3.0.1":
    sys.stderr.write(f"[trilobite] WARNING: manifold3d {_MANIFOLD_V} != pinned 3.0.1 — print/measure geometry may carry "
                     f"boolean artifacts (non-manifold pinches, sliver flakes, seam spikes). `pip install -r requirements.txt`.\n")
    sys.stderr.flush()

app = Flask(__name__, static_folder=None)
threading.Thread(target=RECORDER.flush, daemon=True).start()   # send on any measurements stored while the receiver was unreachable
CACHE = os.path.join(ROOT, "web", "cache"); os.makedirs(CACHE, exist_ok=True)

def _build_sig(*names):
    """A short hash of the geometry-builder source. Folded into every print cache key so any change to how parts
    are built (printjoint2 gaps/chamfer/clean(), printfill, the parts/mesh/fields stack) invalidates the cache on
    its own — no manual web/cache/ clear after a deploy. Params live in param_hash(P); this is the code half."""
    h = hashlib.sha1()
    for n in names:
        try:
            with open(os.path.join(ROOT, n), "rb") as f: h.update(f.read().replace(b"\r\n", b"\n"))   # LF-normalize: same key on Windows and in the Docker (LF) build
        except OSError: pass
    return h.hexdigest()[:8]
BUILD_SIG = _build_sig("assemble.py", "joints/pin.py", "joints/flexi.py", "joints/ball.py", "printfill.py", "anatomy/head.py", "anatomy/thorax.py", "anatomy/tail.py", "anatomy/common.py", "mesh.py", "fields.py")
# the isopod model is a separate builder (isopod_model/); its own source hash keys its cache half
ISOPOD_SIG = _build_sig("isopod_model/body.py", "isopod_model/clearance.py", "isopod_model/rows.py", "isopod_model/crescent_head.py", "anatomy/head_crescent.py", "joints/ball.py", "mesh.py", "fields.py")
SHAPED_SIG = _build_sig("isopod_model/body.py", "isopod_model/clearance.py", "isopod_model/rows.py", "isopod_model/shaped_head.py", "isopod_model/head_styles.py", "anatomy/head_crescent.py", "joints/ball.py", "mesh.py", "fields.py")
SHEET_SIG = _build_sig("blueprint.py")   # 10 Dec 2026: in the sheet PNG name, so a blueprint change regenerates sheets even when the build cache is persisted across deploys
STOPS_SIG = _build_sig("isopod_model/stops.py")   # 11 Dec 2026: the curl stops are cut by their own module, so only builds WITH a radius of curvature key on it
def _isopod_body():
    """Import isopod_model/body.py (its intra-package `import crescent_head` needs isopod_model on sys.path)."""
    d = os.path.join(ROOT, "isopod_model")
    if d not in sys.path: sys.path.insert(0, d)
    import body as IBODY
    return IBODY

def _head_styles():
    """isopod_model/head_styles.py (the named heads: a silhouette + a sculpted face each)."""
    _isopod_body(); import head_styles as HS
    return HS

def _head_style(name):
    """A valid head-style name, or None for the approved crescent on the isopod head piece. A SAVED head's name
    (web/heads/<name>.json, from the head editor) or a dict ({"style", "outline", "face"}, the editor's live head) is a
    custom shaped head and is returned resolved (see _head_custom)."""
    if isinstance(name, dict): return _head_custom(name)
    if isinstance(name, str) and name.endswith("-drawing"): _drawing_info(name[:-len("-drawing")])   # 10 Nov 2026: write a missing drawing mirror from its preset's block
    if name and name in _saved_heads(): return _head_custom({"style": name})
    if name == "crescent": return None                                    # the crescent on the isopod head piece, by name
    if not name: name = _isopod_body().DEFAULT_HEAD                          # 25 Oct 2026: no head given = the default head style ('diagram')
    return name if name in _head_styles().STYLES else None

# ---- saved heads: the head editor's "save". One JSON per head in web/heads/ (git-ignored, like records/): the guide
# style it started from and the outline / face edits on top. A saved head is addressed by its name wherever a style
# name goes (the head picker, ?head=, /api/build, /api/sheet, the editor's ?style=), and is re-read at every use, so
# re-saving a name re-keys every build made with it (the cache key hashes the resolved numbers).
HEADS = os.path.join(ROOT, "web", "heads")
_HEAD_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{0,39}$")

def _saved_heads():
    out = {}
    for f in sorted(glob.glob(os.path.join(HEADS, "*.json"))):
        try: d = json.load(open(f)); out[d["name"]] = d
        except Exception: pass
    return out

def _head_custom(spec):
    """A custom shaped head: a guide style's outline and face with edits on top. `spec["style"]` is a guide style, the
    crescent, or a SAVED head (whose own edits then come first, `spec`'s on top). Returns dict(style, base, outline,
    face, id, saved): `base` the guide style the geometry rests on, the outline fully resolved, `face` as edits on the
    crescent's own face, both validated (unknown keys raise KeyError), and `id`, a short hash of the resolved numbers
    for the cache key; `saved` the saved head's record when `style` named one."""
    HS = _head_styles(); import shaped_head as SH; from anatomy import head_crescent as HC
    style = spec.get("style") or "crescent"; saved = None
    o_edits = {k: (v if k in ("trace", "dots") else float(v)) for k, v in (spec.get("outline") or {}).items()}   # 20 Oct 2026: "trace" is a point list (7 Nov: "dots" too)
    if spec.get("trace") is not None: o_edits["trace"] = spec.get("trace")                               # (also accepted at the top level)
    f_edits = {k: float(v) for k, v in (spec.get("face") or {}).items()}
    if style in _saved_heads():
        saved = _saved_heads()[style]; style = saved.get("style") or "crescent"
        o_edits = dict(saved.get("outline") or {}, **o_edits); f_edits = dict(saved.get("face") or {}, **f_edits)
    if o_edits.get("trace") in ([], None) and "trace" in o_edits: o_edits.pop("trace")                  # [] = "drop the trace"
    if o_edits.get("dots") in ([], None) and "dots" in o_edits: o_edits.pop("dots")                     # [] = "no dots"
    # the base face is what the BUILD would use: the default preset with the style's schema values (eyeSize, glabInflate ...)
    # mapped through body.face_of, then the style's own face keys on top -- so the drawing matches the solid
    IBODY = _isopod_body(); P0 = schema.coerce(dict(schema.preset(schema.DEFAULT_PRESET), **(HS.style(style)[1] if style in HS.STYLES else {})), base=schema.table_defaults())
    base_face = IBODY.face_of(P0, HS.style(style)[0] if style in HS.STYLES else None)
    base_out = HS.outline(style)                                  # "crescent" = the kit's silhouette (head_styles.OUTLINES); unknown = {}
    outline = SH.outline_of(dict(base_out, **o_edits))
    face = HC.face_of(dict(base_face, **f_edits))
    face_edits = {k: v for k, v in face.items() if v != HC.FACE.get(k) or v != base_face.get(k)}   # what differs from the crescent's own face -- and (9 Nov 2026) what
    # the page set back to the crescent's value over a style that differs (Terataspis' tubercles 0 on the lichas style came back as 0.45)
    blob = json.dumps(dict(o=outline, f=face), sort_keys=True).encode()
    return dict(style=spec.get("style") or "crescent", base=style, outline=outline, face=face_edits, id=hashlib.sha1(blob).hexdigest()[:10],
                saved=(dict(name=saved["name"], style=saved.get("style") or "crescent", outline=saved.get("outline") or {}, face=saved.get("face") or {}) if saved else None))

def _iso_key(P, head=None, body=None, rad=None):
    """Cache key of an isopod-model build. A head style has its own key and its own builder-source hash, so the
    crescent's cached builds are untouched by anything in the shaped-head code. A custom head (dict) keys on the hash
    of its resolved outline + face."""
    h = _head_style(head); spec = _body_spec(body)
    b = "" if spec is None else f"-b-{_body_id(P, spec)}"          # a rows-model body: its own id in the key
    # 11 Dec 2026: a radius of curvature cuts curl stops into the pieces (isopod_model/stops.py), so it has its own build: the
    # same key + the radius, the stops' source and the joints there are. No radius = the key (and the cached build) as before.
    r = "" if not rad else f"-r{int(round(float(rad) * 100))}-{STOPS_SIG[:6]}{_library_sig()}"
    if isinstance(h, dict): return schema.param_hash(P) + f"-h-custom-{h['id']}{b}-" + SHAPED_SIG + r
    return schema.param_hash(P) + ("-i" + ISOPOD_SIG if h is None else f"-h-{h}-" + SHAPED_SIG) + b + r

def blueprint_lib():
    import blueprint
    return blueprint.CURL_LIBRARY, blueprint.CURL_PRINTED

def _library_sig():
    import hashlib, blueprint
    return hashlib.sha1(repr(tuple(blueprint.CURL_LIBRARY)).encode()).hexdigest()[:4]

def _build_isopod(P, folder, head=None, body_spec=None, preview=False, print_prep=False):
    """Build the isopod model at print mm: isopod body + ball joints + either the crescent on the isopod head piece
    (head None) or a head style drawn on its own silhouette (3 Oct 2026). The style's outline and sculpt keys are
    build options; P is used as given (the page applies a style's parameter values to P when it is picked, so the
    sliders show them and stay editable). Returns (parts, man-fields)."""
    IBODY = _isopod_body(); h = _head_style(head)
    rows = _body_spec(body_spec); rad = None if preview else _curl_radius(body_spec)   # 11 Dec 2026: the radius of curvature, if the body carries one
    if rad and not print_prep:
        got = _stops_on_cached(P, folder, head, rows, rad)        # the same animal without a radius is already built: only the stops are cut
        if got: return got
    if h is None: parts, plans, PV, K = IBODY.build(P, "isopod", rows=rows, preview=preview)
    elif isinstance(h, dict):                                   # the head editor's head: its own outline + face
        parts, plans, PV, K = IBODY.build(P, "shaped", face=h["face"], outline=h["outline"], rows=rows, preview=preview)
    else:
        HS = _head_styles(); face, _ = HS.style(h)
        parts, plans, PV, K = IBODY.build(P, "shaped", face=face, outline=HS.outline(h), rows=rows, preview=preview)
    s = K["s"]                                                  # model units -> print mm
    pieces = [p.copy().apply_scale(1.0 / s) for p in parts]
    ri = getattr(IBODY, "ROWS_INFO", {}) or {}
    names = ["head"] + [f"seg{i}" for i in range(len(pieces) - 2)] + ["tail"]
    pivots = [[float(y / s), float(z / s)] for (y, z) in PV]    # per-joint pivot (y, z) in print mm, for the viewer's pose
    stops = None
    if rad: pieces, stops = _cut_stops(P, rows, rad, pieces, pivots, float(K.get("kit", 1.0)))   # 11 Dec 2026: the curl stops the radius asks for
    opened = None
    if not preview and print_prep:                             # 8 Dec 2026: the clearance cut (open_tight) is slow (minutes), so it is deferred to the STL
        try:                                                    # download (api_stl runs it on the cached pieces); the interactive build skips it
            import clearance as CL
            pieces, opened = CL.open_tight(pieces, names, IBODY.ISO_CLEAR * float(K.get("kit", 1.0)))
        except Exception as ex: opened = dict(error=str(ex)[:160])
    catch = None
    if not preview and print_prep and len(pieces) > 1:         # 8 Dec 2026: catches is the other time pig (it slides every joint six ways until it collides, so it
        try:                                                    # scales with joint count -- minutes on a long animal) and is only a report, so it too is off the build
            import clearance as CL
            catch = CL.catches(pieces, pivots, float(K.get("kit", 1.0)))
        except Exception as ex: catch = None; print("[catch] not measured:", str(ex)[:160], flush=True)
    out = []
    for name, m in zip(names, pieces):
        if not preview: m.export(os.path.join(folder, f"{name}.glb"))           # the viewer reads the STL; the GLB is for downloads
        m.export(os.path.join(folder, f"{name}.stl"))
        out.append(dict(name=name, url=f"/files/{os.path.basename(folder)}/{name}.glb", stl=f"/files/{os.path.basename(folder)}/{name}.stl",
                        bodies=len(__import__("mesh").bodies(m)), watertight=bool(m.is_watertight), volume=round(float(m.volume), 1)))
    import kinematics as KIN
    kit = float(K.get("kit", 1.0))                              # 10 Nov 2026: the joint kit as printed, x the isopod's (the sheet's ball and clearance)
    kin = dict(names=names, pivots=pivots, kit=round(kit, 4),   # pivots present => the viewer poses about per-joint pivots (ball joints)
               profile=[round(a / KIN.HEAD_DEG, 4) for a in KIN.profile(len(pivots))],   # each joint's share of the head angle (Esteve profile)
               profile_source=KIN.SOURCE)
    if stops: kin.update(stops)
    try:                                                        # 26 Oct 2026: where the builder put the eye (print mm), for the sheet's lens drawing
        Sh = plans[0][2]; Eh = Sh.get("eye") if isinstance(Sh, dict) else None
        if Eh and not Eh.get("blind") and float(P.get("eyeSolid", 0)) > 0.5 and float(P.get("eyeSize", 0)) > 0.01:
            kin["eye"] = [round(float(Eh["xe"]) / s, 3), round((float(Eh["ye"]) + float(plans[0][3])) / s, 3), round(float(Eh["eR"]) / s, 3)]
    except Exception: pass
    # the checks (11 Oct 2026): the build has already refused invalid parts (body.MeshError); here what a slicer and the
    # chain would still notice -- parts touching at rest, and the debris the clean-up removed
    if preview: return out, kin, dict(print_valid=False, preview=True, notes=["preview: the pieces as drawn, before the joint clearances -- the printable pieces are being finished"], touching=[], debris_mm3={})
    import check as CHECK
    touching = [dict(a=names[k], b=names[j], mm3=round(v / s ** 3, 3)) for k, j, v in CHECK.contacts(parts, [(y, z) for y, z in PV], 0.0)]
    dropped = {names[k]: round(v / s ** 3, 3) for k, v in getattr(IBODY, "LAST_DROPPED", {}).items() if v > 0}
    cut = {k: v for k, v in dropped.items() if v > 20.0}                  # more than debris: the clearances severed anatomy (parts overlapped)
    gap_min = (opened or {}).get("min_gap"); gap_ok = gap_min is None or gap_min >= 0.85 * IBODY.ISO_CLEAR * kit   # the ball swept by an icosphere: 0.95 of the gap is the cut's floor
    checks = dict(print_valid=all(p["watertight"] and p["bodies"] == 1 for p in out) and not touching and not cut and gap_ok, min_gap_mm=gap_min, catch=catch,
                  notes=_size_notes(pieces, kit, ri) + (_gap_notes(opened, IBODY.ISO_CLEAR * kit) if opened else ["joint clearances are cut when you download the STL (adds ~1-2 min the first time)"]) + (__import__("clearance").catch_notes(catch, names) if catch else []) + [f"{t['a']} and {t['b']} touch at rest: {t['mm3']} mm3" for t in touching]
                        + [f"free {n}" for n in (getattr(IBODY, "ROWS_INFO", {}) or {}).get("free_notes", [])]
                        + [f"spine audit: {n}" for n in getattr(IBODY, "LAST_AUDIT", [])]
                        + [f"{names[k]}: {v / s ** 3:.1f} mm3 below the bed cut off" for k, v in getattr(IBODY, "LAST_BED_CUT", {}).items() if v / s ** 3 > 0.05]
                        + (lambda r: [] if not r[1] else [f"enrolment: the pieces collide before the tail tucks under the head -- {r[1][0][0]} hits {r[1][0][1]} ({r[1][0][2]} mm3); it enrols to {r[0]:.0f} of 180 deg"])(IBODY.enrol_check(parts, [(nm,) for nm in names], PV, s))
                        + [f"{k}: {v:.0f} mm3 cut away by the clearances (it overlapped the part ahead; a forward sweep or a long overlap?)" for k, v in cut.items()]
                        + ([f"debris dropped (mm3): {dropped}"] if dropped and not cut else []),
                  touching=touching, debris_mm3=dropped)
    return out, kin, checks
LOCK = threading.Lock()          # one build or measurement at a time (the lab workstation has one job's worth of RAM to spare)
# Restraint so one slow/wedged job can't jam the whole single-job server (10 Dec 2026):
#  - VISIBILITY: builder_status() (in /api/progress and /api/live) reports what holds the builder, which animal, since
#    when, and how many requests are waiting -- so "what gives?" is one request, not a guess.
#  - CAP THE LINE: at most MAX_WAITING requests may queue; beyond that, BuilderBusy -> 503 at once (the page shows it).
#  - LOCK-WAIT backstop: a waiter gives up after LOCK_WAIT_S and gets 503 rather than hanging forever.
#  - WATCHDOG (last resort only): if a holder is stuck past BUILD_MAX_S (20 min), exit so Docker (restart: unless-stopped)
#    brings us back clean. Deliberately long -- a real build must never trip it.
import contextlib as _contextlib
LOCK_WAIT_S = 90
MAX_WAITING = 1                  # at most this many requests queued behind the running job; the rest get "busy, try again"
BUILD_MAX_S = 1200               # watchdog cap (20 min): last resort for a truly wedged holder only
_BSTATE = threading.Lock()       # guards the fields below
_LOCK_HOLDER = None              # {"label", "since"} of whoever holds the builder, or None
_LOCK_WAITING = 0                # requests currently blocked waiting for the builder
class BuilderBusy(Exception): pass
@_contextlib.contextmanager
def builder_lock(label="", wait=LOCK_WAIT_S, cap=True):
    global _LOCK_HOLDER, _LOCK_WAITING
    with _BSTATE:
        if cap and _LOCK_WAITING >= MAX_WAITING:
            raise BuilderBusy("the builder already has a job running and one waiting — try again in a moment")
        _LOCK_WAITING += 1
    try: got = LOCK.acquire(timeout=wait)
    finally:
        with _BSTATE: _LOCK_WAITING -= 1
    if not got: raise BuilderBusy("the builder is busy with another job right now — try again in a moment")
    with _BSTATE: _LOCK_HOLDER = {"label": label, "since": time.time()}
    try: yield
    finally:
        with _BSTATE: _LOCK_HOLDER = None
        LOCK.release()
def builder_status():
    """What holds the builder, since when, and how many are waiting -- the visibility the page/operator needs."""
    with _BSTATE: h = dict(_LOCK_HOLDER) if _LOCK_HOLDER else None; w = _LOCK_WAITING
    if h: h["held_s"] = round(time.time() - h["since"], 1)
    return dict(busy=bool(h), holder=h, waiting=w, max_waiting=MAX_WAITING)
def _builder_watchdog():
    while True:
        time.sleep(30)
        with _BSTATE: h = dict(_LOCK_HOLDER) if _LOCK_HOLDER else None
        if h and time.time() - h["since"] > BUILD_MAX_S:
            print(f"[watchdog] builder stuck on {h.get('label')} for {int(time.time()-h['since'])}s (> {BUILD_MAX_S}s) -- exiting for a clean restart", flush=True)
            os._exit(1)
threading.Thread(target=_builder_watchdog, daemon=True).start()
@app.errorhandler(BuilderBusy)
def _builder_busy(_e): return jsonify(error=str(_e) or "the builder is busy; try again in a moment", busy=True), 503   # synchronous endpoints (sheet, measure, coupon, stl); the keepalive build handles it itself

# ---- the build manager (10 Dec 2026): several isopod builds at once, each in its own worker process (web/build_worker.py).
# Separate processes because the build keeps state in module globals (two in one process would corrupt each other), and
# because a worker can be killed to cancel cleanly. BUILD_SLOTS run concurrently; a duplicate of a build already running
# WAITS for it (single-flight) rather than starting another; a build nobody is polling for ~NO_POLL_CANCEL_S, with no
# waiter, is killed and its partial folder removed (the manifest is written by the worker only on success -> save-on-finish).
import subprocess
BUILD_SLOTS = int(os.environ.get("TRILO_BUILD_SLOTS", "8"))
BUILD_CUTTER_WORKERS = os.environ.get("TRILO_WORKERS", "2")       # per-build cutter pool (cores // slots on the box); passed to each worker
NO_POLL_CANCEL_S = 30
MAX_SLOT_WAITERS = BUILD_SLOTS                                    # bound the queue behind full slots; beyond -> busy
_build_slots = threading.BoundedSemaphore(BUILD_SLOTS)
_builds = {}                                                     # key -> {proc, folder, started, last_poll, waiters, token}
_builds_lock = threading.Lock()
_slot_waiters = 0
def _note_poll(key):
    with _builds_lock:
        b = _builds.get(key)
        if b: b["last_poll"] = time.time()
def builds_status():
    with _builds_lock:
        return [dict(key=k, held_s=round(time.time()-b["started"],1), idle_s=round(time.time()-b["last_poll"],1), waiters=b["waiters"]) for k, b in _builds.items()]
def _relay_worker(proc, folder, token):
    """Forward the worker's live.jsonl into GROW[token] while it builds, so /api/live serves the events unchanged."""
    live_path = os.path.join(folder, "live.jsonl"); seen = 0
    while True:
        alive = proc.poll() is None
        try:
            if token and os.path.exists(live_path):
                lines = open(live_path, encoding="utf-8").read().splitlines()
                for ln in lines[seen:]:
                    try:
                        e = json.loads(ln); ev = e.pop("ev"); e.pop("seq", None); e.pop("t", None); GROW.event(token, ev, **e)
                    except Exception: pass
                seen = len(lines)
        except Exception: pass
        if not alive: return
        time.sleep(0.3)
def run_isopod_build(key, folder, jobspec, token, notes):
    """Build key in a worker process; return (status, manifest_text). Single-flight + slot cap + relay + save-on-finish."""
    global _slot_waiters
    manifest = os.path.join(folder, "manifest.json")
    if token: GROW.start(token, key); GROW.event(token, "queued")   # the page shows "waiting for the builder" until a worker picks it up
    if os.path.exists(manifest):                                    # built meanwhile
        if token: GROW.event(token, "cached")
        return 200, open(manifest, encoding="utf-8").read()
    with _builds_lock: existing = _builds.get(key); existing and existing.__setitem__("waiters", existing["waiters"] + 1)
    if existing is not None:                                        # single-flight: wait for the build already running, then serve it
        try: existing["proc"].wait()
        finally:
            with _builds_lock:
                b = _builds.get(key)
                if b: b["waiters"] -= 1
        if os.path.exists(manifest):
            if token: GROW.event(token, "cached")                   # our own page replays from the finished manifest
            return 200, open(manifest, encoding="utf-8").read()
        return 500, json.dumps(dict(key=key, parts=[], error="the build this request joined did not finish"))
    with _builds_lock:
        if _slot_waiters >= MAX_SLOT_WAITERS: raise BuilderBusy("the builder is at capacity — try again in a moment")
        _slot_waiters += 1
    try: got = _build_slots.acquire(timeout=LOCK_WAIT_S)
    finally:
        with _builds_lock: _slot_waiters -= 1
    if not got: raise BuilderBusy("the builder is busy with other animals right now — try again in a moment")
    os.makedirs(folder, exist_ok=True); jf = os.path.join(folder, "_job.json")
    json.dump(dict(jobspec, folder=folder, key=key, notes=notes), open(jf, "w"), default=str)
    env = dict(os.environ, TRILO_WORKERS=str(BUILD_CUTTER_WORKERS))
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "web", "build_worker.py"), jf], env=env)
    with _builds_lock: _builds[key] = dict(proc=proc, folder=folder, started=time.time(), last_poll=time.time(), waiters=0, token=token)
    try: _relay_worker(proc, folder, token)
    finally:
        _build_slots.release()
        with _builds_lock: _builds.pop(key, None)
    if proc.returncode == 0 and os.path.exists(manifest):
        _evict(); return 200, open(manifest, encoding="utf-8").read()
    err = "build failed"
    try: err = json.load(open(os.path.join(folder, "error.json"))).get("error", err)
    except Exception: pass
    shutil.rmtree(folder, ignore_errors=True)                     # failed/killed: leave nothing to serve
    return 500, json.dumps(dict(key=key, parts=[], error=err))
def _build_reaper():
    while True:
        time.sleep(5); now = time.time()
        for key, b in list(_builds.items()):
            with _builds_lock: stale = (now - b["last_poll"] > NO_POLL_CANCEL_S) and b["waiters"] <= 0 and b["token"]
            if stale and b["proc"].poll() is None:
                print(f"[reaper] no poll for {key} in {int(now-b['last_poll'])}s, no waiter — cancelling the build", flush=True)
                try: b["proc"].kill()
                except Exception: pass
threading.Thread(target=_build_reaper, daemon=True).start()
MEASURED = {}                    # param hash -> last instrument result (so the sheet can carry the reading and the enrolled pose)
PROGRESS = {"done": 0, "total": 0}   # parts finished in the build now running; the page polls it for its loading count
                                     # (one build at a time, held by LOCK, so a single global is enough)
PORT = int(os.environ.get("PORT", 8765))   # the lab tunnel (trilomorph.org) points at 8765, the legacy port

# ---- prism points (31 Oct 2026): every distinct animal built is logged as its hash + the four Raup-prism coordinates
# (c=cephFrac, p=pygFrac, n=segCount, r=widthThoraxRear) so /prism accumulates a live cloud over every build anyone does.
# Just the five numbers per animal (~40 bytes), never the mesh -- the STLs would be gigabytes. Deduped by hash; the flat
# file survives restarts. Point it at a persistent volume with TRILO_PRISM_POINTS on the deploy box.
PRISM_POINTS = os.environ.get("TRILO_PRISM_POINTS") or os.path.join(ROOT, "data", "prism_points.csv")
_PRISM_SEEN = set(); _PRISM_LOCK = threading.Lock()
def _prism_init():
    try:
        with open(PRISM_POINTS, encoding="utf-8") as f:
            for line in f:
                h = line.split(",", 1)[0].strip()
                if h: _PRISM_SEEN.add(h)
    except OSError: pass
_prism_init()
def _record_point(P):
    """Log this animal's hash + Raup-prism coordinates once. Cheap, deduped, best-effort: a build is never failed
    because the point could not be written."""
    try:
        h = schema.param_hash(P)
        if h in _PRISM_SEEN: return
        with _PRISM_LOCK:
            if h in _PRISM_SEEN: return
            _PRISM_SEEN.add(h)
            os.makedirs(os.path.dirname(PRISM_POINTS) or ".", exist_ok=True)
            with open(PRISM_POINTS, "a", encoding="utf-8") as f:
                f.write(f"{h},{float(P['cephFrac']):.4f},{float(P['pygFrac']):.4f},{int(P['segCount'])},{float(P['widthThoraxRear']):.4f}\n")
    except Exception: pass

# ---- maintenance mode: flip to False (or delete this block) to bring the generator back. While True, every
# route - the page, every /api/*, every /files/* - returns this instead of running any real code.
MAINTENANCE = False
MAINTENANCE_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Trilobite Morphospace</title>
<style>html,body{height:100%;margin:0;background:#000;color:#fff;font-family:"Helvetica Neue",Helvetica,Arial,sans-serif}
body{display:flex;align-items:center;justify-content:center}
h1{font-size:1.6rem;letter-spacing:.18em;text-transform:uppercase;font-weight:normal}</style></head>
<body><h1>Under maintenance</h1></body></html>"""

@app.before_request
def _maintenance_gate():
    if MAINTENANCE:
        return MAINTENANCE_HTML, 503

# ---------------------------------------------------------------- the site password (17 Oct 2026)
# TRILO_SITE_PASSWORD set => every request needs the signed cookie /login issues (or, on /api/agent/* and /llms.txt, the
# agent token). Unset => open, with a warning in the log. The cookie is signed with TRILO_SECRET_KEY (set it in .env so
# logins survive a restart; otherwise a key is drawn per process and everyone logs in again after a deploy).
import hmac, secrets
SITE_PASSWORD = os.environ.get("TRILO_SITE_PASSWORD", "").strip()
app.secret_key = os.environ.get("TRILO_SECRET_KEY") or secrets.token_hex(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax", PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 30)
if not SITE_PASSWORD:
    sys.stderr.write("[trilobite] WARNING: TRILO_SITE_PASSWORD is not set: the site is open to anyone.\n"); sys.stderr.flush()
LOGIN_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>trilobite morphospace</title>
<style>:root{--bg:#000;--ink:#fff;--dim:#9a9a9a;--line:#333}
body{margin:0;background:var(--bg);color:var(--ink);font-family:Helvetica,Arial,sans-serif;min-height:100vh;display:flex;align-items:center;justify-content:center}
form{width:min(360px,calc(100vw - 32px));display:grid;gap:18px}
h1{font-size:.8rem;letter-spacing:.22em;text-transform:uppercase;font-weight:normal;margin:0;color:var(--dim)}
input{background:transparent;border:0;border-bottom:1px solid var(--ink);color:var(--ink);font:inherit;font-size:1rem;padding:8px 0;outline:none;width:100%}
button{background:var(--ink);color:var(--bg);border:0;font:inherit;font-size:.8rem;letter-spacing:.18em;text-transform:uppercase;padding:12px;cursor:pointer}
p{margin:0;font-size:.75rem;color:var(--dim);letter-spacing:.04em}</style></head>
<body><form method="post" action="/login"><h1>Trilobite morphospace</h1>
<input type="password" name="password" placeholder="password" autofocus autocomplete="current-password">
<input type="hidden" name="next" value="%NEXT%"><button type="submit">Enter</button>%MSG%</form></body></html>"""

def _logged_in():
    from flask import session
    return bool(SITE_PASSWORD) and session.get("site") == hashlib.sha256(SITE_PASSWORD.encode()).hexdigest()[:16]

@app.route("/login", methods=["GET", "POST"])
def login():
    from flask import session, redirect
    nxt = request.values.get("next") or "/"
    if not re.fullmatch(r"/[A-Za-z0-9_\-/.?=&%]*", nxt): nxt = "/"                      # same-site paths only
    if not SITE_PASSWORD: return redirect(nxt)
    if request.method == "POST":
        given = (request.form.get("password") or "").strip()
        if hmac.compare_digest(given.encode(), SITE_PASSWORD.encode()):
            session.permanent = True; session["site"] = hashlib.sha256(SITE_PASSWORD.encode()).hexdigest()[:16]
            return redirect(nxt)
        time.sleep(0.5)                                                                   # slow a guesser down
        return LOGIN_HTML.replace("%NEXT%", nxt).replace("%MSG%", "<p>wrong password</p>"), 401
    return LOGIN_HTML.replace("%NEXT%", nxt).replace("%MSG%", "")

@app.get("/logout")
def logout():
    from flask import session, redirect
    session.pop("site", None); return redirect("/login")

@app.before_request
def _password_gate():
    if not SITE_PASSWORD or _logged_in(): return None
    p = request.path
    if p in ("/login", "/logout", "/loading.gif") or p.startswith("/static/"): return None
    if p.startswith("/api/agent/") or p == "/llms.txt":                                   # programs: the agent token stands in for the cookie
        tok = os.environ.get("TRILO_AGENT_TOKEN", "").strip()
        if not tok:
            try: tok = open(os.environ.get("TRILO_AGENT_TOKEN_FILE") or os.path.join(ROOT, "web", "agent_token.txt"), encoding="utf-8").read().strip()
            except OSError: tok = ""
        if tok and (request.args.get("token") == tok or request.headers.get("Authorization") == "Bearer " + tok): return None
    if p.startswith("/api/") or p.startswith("/files/"):
        return jsonify(error="this site needs a password: open / in a browser and log in"), 401
    from flask import redirect
    return redirect("/login?next=" + __import__("urllib.parse").parse.quote(request.full_path.rstrip("?"), safe="/?=&"))

def _params_meta():
    return [dict(key=p.key, label=p.label, default=p.default, lo=p.lo, hi=p.hi, step=p.step, kind=p.kind, doc=p.doc, unit=p.unit, group=p.group)
            for p in schema.PARAMS]

def _presets():
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "presets", "*.json"))):
        n = os.path.basename(f)[:-5]
        if not n.startswith("_"): out[n] = json.load(open(f))["params"]
    for n in schema.PRESETS: out.setdefault(n, schema.preset(n))
    return out

@app.get("/")
def index(): return send_file(os.path.join(ROOT, "web", "tree.html"))                   # front page = the ten order presets (the tree page's blueprint menu); the editor is at /studio

@app.get("/generator")
def generator(): return send_file(os.path.join(ROOT, "web", "index.html"))             # the parametric generator (blueprint / 3D / measure / params), now the build backend

@app.get("/tree")
def tree(): return send_file(os.path.join(ROOT, "web", "tree.html"))                  # the ring/spiral family tree

@app.get("/family-tree")
def family_tree(): return send_file(os.path.join(ROOT, "web", "tree.html"))            # alias -> the same page

@app.get("/head")
def head_page(): return send_file(os.path.join(ROOT, "web", "head.html"))              # the head editor (p5): plan + elevation with handles

@app.get("/body")
def body_page(): return send_file(os.path.join(ROOT, "web", "body.html"))              # the body editor (p5): the rows, head to tail tip

@app.get("/studio")
def studio_page(): return send_file(os.path.join(ROOT, "web", "studio.html"))          # the combined editor (p5): head + body on one whole-animal drawing

@app.get("/prism")
def prism_page(): return send_file(os.path.join(ROOT, "web", "prism.html"))            # the Raup prism (30 Oct 2026): click a point, build it, see where it sits

@app.get("/api/prism/points")
def api_prism_points():
    """The live cloud (31 Oct 2026): every distinct animal built here, as [hash, c, p, n, r]. Read fresh from the file
    so a just-built animal shows up without a restart. Numbers only -- the meshes are never kept."""
    out = []
    try:
        with open(PRISM_POINTS, encoding="utf-8") as f:
            for line in f:
                q = line.rstrip("\n").split(",")
                if len(q) >= 5:
                    try: out.append([q[0], float(q[1]), float(q[2]), int(float(q[3])), float(q[4])])
                    except ValueError: pass
    except OSError: pass
    return jsonify(points=out)

# ---- saved bodies (the body editor's "save"): web/bodies/<name>.json = {name, preset, spec, doc}. A saved body's
# name goes wherever a body spec goes (?body=name, /api/build "body").
BODIES = os.path.join(ROOT, "web", "bodies")

def _saved_bodies():
    out = {}
    for f in sorted(glob.glob(os.path.join(BODIES, "*.json"))):
        try: d = json.load(open(f)); out[d["name"]] = d
        except Exception: pass
    return out

def _body_spec(body):
    """A body spec (dict), or a saved body's name -> its spec; None/''/'preset' = the preset's rows untouched (None)."""
    if body is None or body == "" or body == "preset": return None
    if isinstance(body, str):
        if body.endswith("-drawing"): _drawing_info(body[:-len("-drawing")])                 # 10 Nov 2026: as in _head_style
        d = _saved_bodies().get(body)
        if d is None: raise KeyError(f"no saved body '{body}'")
        return _no_radius(d.get("spec") or {})
    return _no_radius(body)

# 11 Dec 2026: a body may carry its RADIUS OF CURVATURE, spec["curl_radius"] (MODEL mm, as every length in a body spec): the
# cylinder the rolled animal is asked to sit around. The studio's third drawing sets it, it is saved with the body, and the
# sheet draws it (blueprint._radius_angles) at the build's own print scale (_radius_print). The pieces do not depend on it
# yet, so it is kept OUT of the rows model and of the build's cache key (_body_spec strips it): two radii share one build.
def _no_radius(spec):
    d = dict(spec); d.pop("curl_radius", None); return d

def _curl_radius(body):
    """The radius of curvature (model mm) a body spec (or a saved body's name) carries, or None. Raises ValueError outside 0.5..1000."""
    if isinstance(body, str): body = (_saved_bodies().get(body) or {}).get("spec") or {}
    if not isinstance(body, dict) or body.get("curl_radius") in (None, "", 0, 0.0): return None
    try: r = float(body["curl_radius"])
    except (TypeError, ValueError): raise ValueError("curl_radius: a number of mm")
    if not (0.5 <= r <= 1000.0): raise ValueError("curl_radius: 0.5 to 1000 (model mm)")
    return round(r, 2)

def _radius_print(P, spec, rad, print_pivots):
    """A body's radius of curvature in PRINT mm: model mm x the built animal's scale, read off its joints (the built
    pivots' span over the diagram's; the built chain has the head joint in front). None when there is no radius or no scale."""
    if not rad: return None
    try:
        _isopod_body(); import rows as RW
        pm = [float(q[0]) for q in RW.diagram(P, spec or {})["pivots"]]; pp = [float(q[0]) for q in print_pivots]
        if len(pp) == len(pm) + 1 and len(pm) > 1 and pm[-1] > pm[0]: return float(rad) * (pp[-1] - pp[1]) / (pm[-1] - pm[0])
    except (KeyError, ValueError, TypeError, IndexError): pass
    return None

def _cut_stops(P, rows, rad, pieces, pivots, kit):
    """Cut the curl stops a radius of curvature asks for into built pieces (print mm). Each joint's stop is the library
    joint nearest what the radius needs there (blueprint._radius_angles); a joint that asks for the kit's own 36 degrees
    is left as built. Returns (pieces, {"curl_radius_mm", "stops": [per joint: asked, label, pad_mm3, measured | left]})."""
    import blueprint as BP
    _isopod_body(); import stops as ST
    r_mm = _radius_print(P, rows, rad, pivots)
    if not r_mm: return pieces, dict(curl_radius_mm=None, stops=[])
    bed = float(min(m.bounds[0][2] for m in pieces))
    ang = BP._radius_angles(pivots, r_mm, bed)
    pieces, rep = ST.apply(pieces, pivots, [a if a < max(BP.CURL_LIBRARY) else None for a in ang], kit, own_stop=float(max(BP.CURL_LIBRARY)))
    for row, a in zip(rep, ang): row["asked"] = float(a); row["cut"] = "pad_mm3" in row
    return pieces, dict(curl_radius_mm=round(float(r_mm), 2), stops=rep)

def _stops_on_cached(P, folder, head, rows, rad):
    """A build WITH a radius of curvature, made from the cached build of the same animal without one: its pieces are read
    back, the stops are cut, and the pieces, manifest fields and checks are written for the new key. None when that build
    is not in the cache (the caller then builds in full)."""
    import trimesh, shutil
    bfolder = os.path.join(CACHE, _iso_key(P, head, rows)); bman = os.path.join(bfolder, "manifest.json")
    if os.path.abspath(bfolder) == os.path.abspath(folder) or not os.path.exists(bman): return None
    try:
        man = json.load(open(bman)); parts = [p for p in man.get("parts", []) if "error" not in p]; kin = dict(man.get("kinematics") or {})
        if not parts or not kin.get("pivots") or man.get("joint") != "isopod": return None
        names = [p["name"] for p in parts]; pieces = [trimesh.load(os.path.join(bfolder, nm + ".glb"), force="mesh") for nm in names]
    except (OSError, ValueError, KeyError): return None
    new, stops = _cut_stops(P, rows, rad, pieces, kin["pivots"], float(kin.get("kit", 1.0)))
    out = []
    for name, m0, m, p0 in zip(names, pieces, new, parts):
        rec = dict(name=name, url=f"/files/{os.path.basename(folder)}/{name}.glb", stl=f"/files/{os.path.basename(folder)}/{name}.stl")
        if m is m0:                                                         # a piece the stops did not touch is the cached build's own file, and keeps its checks
            for ext in (".glb", ".stl"): shutil.copyfile(os.path.join(bfolder, name + ext), os.path.join(folder, name + ext))
            rec.update(bodies=p0.get("bodies"), watertight=p0.get("watertight"), volume=p0.get("volume"))
        else:
            m.export(os.path.join(folder, f"{name}.glb")); m.export(os.path.join(folder, f"{name}.stl"))
            rec.update(bodies=len(__import__("mesh").bodies(m)), watertight=bool(m.is_watertight), volume=round(float(m.volume), 1))
        out.append(rec)
    kin.update(stops); kin["stops_from"] = "cached build"                 # the worker tells the build animation to replay (nothing was drawn live)
    checks = dict(man.get("print") or {}); checks.pop("min_gap_mm", None); checks.pop("catch", None)     # the clearance cut of THESE pieces runs at download, as for any build
    checks["print_valid"] = bool(checks.get("print_valid")) and all(p["watertight"] and p["bodies"] == 1 for p in out)
    return out, kin, checks

def _iso_problems(P, head, spec):
    """Why this animal cannot be built: the rows' problems (the kit does not fit, the print too big) and the head's
    (its spines would make the print longer than the bed). Checked before a build is started (11 Oct 2026)."""
    _isopod_body(); import rows as RW
    from fields import seg_halfwidth
    out = []
    IB = _isopod_body()
    auto = float(P.get("printLength", 0.0) or 0.0) <= 0 and IB.HAND_SIZE and not (spec or {}).get("print_scale")
    if spec is not None or auto:
        if auto:                                                # 10 Nov 2026: the hand-sized print scales the joint kit with the animal, so
            R = RW.plans(P, spec or {}, strict=False)           # the kit fits wherever it fits at the isopod's pitch (kit 1); the size check
            s18 = RW.default_scale(R["rows"]); scale = s18 * IB.hand_ratio(1e9, IB.kit_fit18(R["rows"]))   # is at the smallest the build may go (the joint floor)
            out += RW.problems(R["rows"], scale, R["term_spine"], kit=IB.KIT_MIN); L_body = R["length"]
        else:
            R = RW.plans(P, spec, strict=False); out += R["problems"]; scale = R["scale"]; L_body = R["length"]
    else: scale = BALL_SCALE(P); L_body = P["length"] * (1 - P["cephFrac"])
    h = _head_style(head)
    if isinstance(h, dict):
        o = h["outline"]; L_ceph = o["length"] * o["width"] * seg_halfwidth(P, 0)      # the head's axial length
        L_tot = L_ceph + max(L_body, L_ceph * o["genal"])       # 9 Nov 2026: the genal spines run BESIDE the body, so the print is the head
        if L_tot * scale > RW.PRINT_MAX_MM: out.append(f"with this head the print would be {L_tot * scale:.0f} mm long; at most {RW.PRINT_MAX_MM:g}")   # plus the longer of body and spines, not all three (a harpetid's prolongations were counted on top of the thorax they lie along)
    return out

def _size_notes(pieces, kit, ri):
    """10 Nov 2026: the print's size and its joints, as notes on the manifest: the whole animal (printed in place, one
    piece on the bed), the kit's ball and clearance at this size, and whether the joint floor kept it above hand size."""
    import trimesh
    IB = _isopod_body(); W, L, H = trimesh.util.concatenate(pieces).extents
    out = [f"print {L:.0f} x {W:.0f} x {H:.0f} mm, one print-in-place piece; joints {kit:.2f} x the isopod's (ball {IB.ISO_BALL_D * kit:.1f} mm, clearance {IB.ISO_CLEAR * kit:.2f} mm)"]
    if ri.get("kit_floor") and max(W, L) > IB.HAND_MM * (1 + IB.SIZE_TOL): out.append(f"held at the smallest joints ({IB.KIT_MIN:.2f} x the isopod's): at {IB.HAND_MM:.0f} mm they would be smaller")
    lv = ri.get("levelled")                                     # 27 Nov 2026: what the build did for joints of KIT_SAFE (body.joint_plan)
    if lv: out.append(f"segment lengths evened out for joints of {IB.KIT_SAFE:.2f} x the isopod's: {min(lv['before']):.1f}-{max(lv['before']):.1f} mm drawn, {min(lv['after']):.1f}-{max(lv['after']):.1f} mm built (model mm; their sum and count kept)")
    if float(ri.get("hand_mm") or IB.HAND_MM) > IB.HAND_MM + 0.5: out.append(f"printed at {max(W, L):.0f} mm, not {IB.HAND_MM:.0f}: its segments are too short for joints of {IB.KIT_SAFE:.2f} x the isopod's at hand size")
    if ri.get("kit_short"): out.append(f"JOINTS MAY PRINT STUCK: {kit:.2f} x the isopod's is below the size that has printed loose ({IB.KIT_SAFE:.2f}); fewer or longer segments, or a larger print, would raise it")
    return out


def _gap_notes(opened, gap):
    """27 Nov 2026: what the clearance pass found and did, as notes on the manifest."""
    if not opened: return []
    if opened.get("error"): return [f"clearance pass failed: {opened['error']}"]
    out = [(f"{p['a']} and {p['b']} were {p['was']:.2f} mm apart: {p['gave']} cut back {p['removed_mm3']:g} mm3, now {p['now']:.2f} mm" if p.get("gave")
            else f"{p['a']} and {p['b']} are {p['was']:.2f} mm apart and could not be opened") for p in opened.get("pairs", [])]
    if opened.get("skipped"): out.append("clearance not checked on: " + ", ".join(opened["skipped"]))
    if opened.get("min_gap") is not None: out.append(f"smallest gap between any two pieces: {opened['min_gap']:.2f} mm (the joint's own clearance is {gap:.2f} mm)")
    return out

def BALL_SCALE(P):
    from joints import ball as BALL
    return BALL.model_scale(P)

def _iso_n_parts(P, spec):
    """How many pieces the isopod build makes: head + tail + the thorax (the rows model's pieces after fusion)."""
    if spec is None: return int(P["segCount"]) + 2
    _isopod_body(); import rows as RW
    return len(RW.plans(P, spec, strict=False)["parts"]) + 1

def _body_id(P, spec):
    """Short hash of the RESOLVED rows (every row's numbers, the groups, the scale), for the cache key."""
    _isopod_body(); import rows as RW
    R = RW.plans(P, spec, strict=False)
    key = dict(rows=R["rows"], groups=R["groups"], scale=R["scale"], ts=R["term_spine"], model=R["model"])
    for k in ("free_spines", "margin_spines", "domes", "textures", "grooves"):                  # 9 Nov 2026: the features drawn on the body are part of the animal too;
        if R.get(k): key[k] = R[k]                                      # added only when present, so every existing key (and its cached build) stays
    if (spec or {}).get("tail_spines") is not None: key["tail_spines"] = spec["tail_spines"]
    blob = json.dumps(key, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:10]

@app.route("/api/body_diagram", methods=["GET", "POST"])
def api_body_diagram():
    """The body editor's drawing. GET ?preset=<order>[&body=<saved>]; POST {"preset", "spec": {...}, "head": <style|saved>}.
    Answers the rows diagram (isopod_model/rows.diagram: outline per row, pieces after fusion, joints, handles,
    the axis profile, the print size) and the head's diagram scaled to the first row, for the page to draw."""
    _isopod_body(); import rows as RW; import shaped_head as SH
    q = request.get_json(force=True, silent=True) or {} if request.method == "POST" else dict(request.args)
    preset = q.get("preset") or schema.DEFAULT_PRESET
    P = _studio_params(preset)                                                   # 8 Nov 2026: with the drawing block's params, when the preset has one
    if P is None: return jsonify(error="no such preset"), 404
    if request.method == "POST" and isinstance(q.get("P"), dict):             # 24 Oct 2026: the studio's edited P (spines, tail), so the drawing shows what Build will build
        try: P = schema.coerce(q["P"], base=P)
        except (KeyError, ValueError, TypeError) as ex: return jsonify(error=f"P: {str(ex)[:160]}"), 400
    try:
        raw = q.get("spec") if request.method == "POST" else q.get("body")
        spec = _body_spec(raw) or {}; rad = _curl_radius(raw)
        if request.method == "GET" and q.get("start") == "boring": spec = {"list": RW.boring(P)}    # the editor's plain starting animal
        D = RW.diagram(P, spec); D["hand_mm"] = float(_isopod_body().HAND_MM); D["curl"] = dict(library=list(blueprint_lib()[0]), printed=list(blueprint_lib()[1]))    # 11 Dec 2026: the hand size, for the studio's estimate of the print scale
        h = _head_custom({"style": q.get("head") or "crescent"}); hd = _diagram_json(SH.diagram(h["outline"], h["face"]))
    except (KeyError, ValueError) as ex:
        return jsonify(error=str(ex)[:200]), 400
    return jsonify(preset=preset, spec=(dict(spec, curl_radius=rad) if rad else spec),      # 11 Dec 2026: the radius goes back with the spec, so the page keeps it
                   diagram=D, head=dict(style=h["style"], diagram=hd), id=_body_id(P, spec), drawing=_drawing_info(preset),
                   presets=sorted(_presets()), saved_bodies=[dict(name=n, preset=d.get("preset"), doc=d.get("doc", "")) for n, d in _saved_bodies().items()])

@app.get("/api/bodies")
def api_bodies():
    return jsonify([dict(name=n, preset=d.get("preset"), head=d.get("head") or "crescent", spec=d.get("spec") or {}, doc=d.get("doc", ""), saved_at=d.get("saved_at")) for n, d in _saved_bodies().items()])

@app.post("/api/macro")
def api_macro():
    """The opening page's macro model made to ROUGHLY mirror the editors (11 Oct 2026). {"P": the page's parameters,
    "preset"?, "head": a style or saved head, "body": a saved body's name or a spec} -> {"P": {schema key: value}}:
    the head's projection (its guide style's values, face keys, the outline's genal spine / front / dome / length)
    laid over P, then the body's (row counts and lengths, the width field, medians of the row numbers, the spine
    field). Nothing is built; the page writes the values into its sliders. Only a SAVED or custom head projects its
    outline: a guide style picked from the list keeps the page's old rule (its parameter values alone)."""
    _isopod_body(); import rows as RW
    q = request.get_json(force=True, silent=True) or {}
    base = _studio_params(q.get("preset")) if q.get("preset") else None
    P = schema.coerce(q.get("P") or (base or {}), base=schema.table_defaults())
    out = {}; info = {}
    try:
        head = q.get("head")
        if head and head != "crescent":
            h = _head_style(head); HS = _head_styles()
            if h is None: return jsonify(error=f"no such head '{head}'"), 404
            if isinstance(h, dict):
                hm = HS.macro(P, h["outline"], h["face"], HS.STYLES.get(h["base"], {}).get("params", {}))
                out.update(hm); P = schema.coerce(dict(P, **hm), base=P); info["head"] = dict(style=h["style"], base=h["base"], keys=sorted(hm))
            else:
                hm = dict(HS.style(h)[1]); out.update(hm); P = schema.coerce(dict(P, **hm), base=P); info["head"] = dict(style=h, keys=sorted(hm))
        spec = _body_spec(q.get("body"))
        if spec is not None:
            bm = RW.macro(P, spec); out.update(bm); info["body"] = dict(keys=sorted(bm), rows=len(RW.plans(P, spec)["rows"]))
    except (KeyError, ValueError) as ex:
        return jsonify(error=str(ex)[:200]), 400
    return jsonify(P=out, info=info)

def _save_body(q):
    """The body editor's save, shared with the drawing block (8 Nov 2026): {"name", "preset", "spec", "head"?, "doc"?} ->
    the stored record. Raises ValueError (a bad name or spec: 400) or KeyError (no such preset or head: 404)."""
    _isopod_body(); import rows as RW
    name = str(q.get("name", "")).strip()
    if not _HEAD_NAME.match(name): raise ValueError("name: letters, digits, _ and -, 1 to 40 characters, starting with a letter")
    if name in _presets() or name == "preset": raise ValueError(f"'{name}' is a preset's name")
    preset = q.get("preset") or schema.DEFAULT_PRESET
    if preset not in _presets(): raise KeyError("no such preset")
    try:
        spec = dict(q.get("spec") or {}); rad = _curl_radius(spec); spec = _no_radius(spec)
        RW.plans(_studio_params(preset), spec, strict=False)   # work in progress may be saved; the build refuses it. 9 Nov 2026: validated against the preset AS THE STUDIO HAS IT (its drawing block's segCount etc.), as the body is built
    except (KeyError, ValueError) as ex: raise ValueError(str(ex)[:200])
    if rad: spec["curl_radius"] = rad                                                      # 11 Dec 2026: the radius of curvature is saved with the body
    head = str(q.get("head") or "crescent")                                                # the head it was drawn with (a style or a saved head)
    if head != "crescent" and _head_style(head) is None: raise KeyError(f"no such head '{head}'")
    rec = dict(name=name, preset=preset, head=head, spec=spec, doc=str(q.get("doc", ""))[:200], saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(BODIES, exist_ok=True); tmp = os.path.join(BODIES, name + ".json.part")
    json.dump(rec, open(tmp, "w"), indent=1); os.replace(tmp, os.path.join(BODIES, name + ".json"))
    return rec

@app.post("/api/bodies")
def api_bodies_save():
    """Save a body: {"name", "preset", "spec", "doc"?}. Name rules as for heads. Re-saving replaces."""
    q = request.get_json(force=True, silent=True) or {}
    try: rec = _save_body(q)
    except ValueError as ex: return jsonify(error=str(ex)[:200]), 400
    except KeyError as ex: return jsonify(error=_msg(ex)), 404
    return jsonify(saved=rec)

def _msg(ex):
    """An exception's message (a KeyError's str() wraps it in quotes)."""
    return str(ex.args[0] if ex.args else ex)[:200]

@app.delete("/api/bodies/<name>")
def api_bodies_delete(name):
    if not _HEAD_NAME.match(name) or name not in _saved_bodies(): return jsonify(error="no such saved body"), 404
    os.remove(os.path.join(BODIES, name + ".json")); return jsonify(deleted=name)

# ---- the drawing block (8 Nov 2026): a preset may carry the animal matched to a reference drawing on the isopod model,
# presets/<order>.json["drawing"] = {"doc", "schema", "model": "isopod", "style": a head style, "params": {schema key:
# value} EDITS over the preset's params, "outline": edits over the style's silhouette, "face": edits over the style's
# face keys, "rows": the body spec's rows, "head"/"body": the saved head and body the block is mirrored to, "page": the
# page that edits it, "saved_at"}. The preset's own params are never touched: they are the instrument's frozen
# reference. The block is what the order's page (/agnostid for agnostida) loads, builds and saves; the mirrored saved
# head/body let the studio open the same head and rows (its parameters stay the preset's: the drawing's live here).
PRESETS_DIR = os.path.join(ROOT, "presets")
DRAWING_PAGES = {"agnostida": "agnostid.html"}                                            # order -> web/<page>

def _preset_record(name):
    f = os.path.join(PRESETS_DIR, f"{name}.json")
    if not _HEAD_NAME.match(name or "") or not os.path.exists(f): raise KeyError("no such preset")
    return f, json.load(open(f))

def _studio_params(name):
    """The preset as the STUDIO and the generator page see it (8 Nov 2026): its params with the drawing block's
    parameter edits laid over them when it has one -- so picking 'agnostida' gives the drawn agnostid. The
    instrument (sweep.py, the library, isopod_model/presets.py) keeps reading presets/*.json["params"] untouched."""
    Pp = _presets().get(name)
    if Pp is None: return None
    try: D = _preset_record(name)[1].get("drawing") or {}
    except KeyError: D = {}
    return schema.coerce(dict(Pp, **(D.get("params") or {})), base=schema.table_defaults())

_MIRRORING = set()

def _drawing_mirror(name, D):
    """Write the drawing block's saved head and body <name>-drawing (web/heads, web/bodies) from the block itself.
    10 Nov 2026: those folders are git-ignored, docker-ignored and bind-mounted on the live box, so a pushed preset
    arrives WITHOUT its mirror and the studio fell back to the plain generator animal. The block is the source of truth:
    rebuild the mirror whenever it is missing or older than the block. Same code path as the drawing save."""
    R = _drawing_resolve(name, D)
    doc = f"the {name} preset's drawing block ({str(D.get('saved_at', ''))[:10]}); its parameters live on {D.get('page') or '/' + name}"
    _save_head(dict(name=D["head"], style=R["style"], outline={k: v for k, v in R["outline"].items() if k != "trace" or v}, face=R["head"]["face"], doc=doc))
    _save_body(dict(name=D["body"], preset=name, head=D["head"], spec=R["body"] or {}, doc=doc))

def _drawing_info(name):
    """{"head", "body"}: the saved head and body a preset's drawing block is mirrored to (written from the block if missing)."""
    try: D = _preset_record(name)[1].get("drawing") or {}
    except KeyError: return None
    if not (D.get("head") and D.get("body")): return None
    h, b = _saved_heads().get(D["head"]), _saved_bodies().get(D["body"])
    stamp = str(D.get("saved_at") or "")
    if name not in _MIRRORING and (h is None or b is None or str(h.get("saved_at") or "") < stamp or str(b.get("saved_at") or "") < stamp):
        _MIRRORING.add(name)                                  # _save_body looks the head up again: no re-entry
        try: _drawing_mirror(name, D)
        except (KeyError, ValueError): return None
        finally: _MIRRORING.discard(name)
    if D["head"] in _saved_heads() and D["body"] in _saved_bodies(): return dict(head=D["head"], body=D["body"], saved_at=D.get("saved_at"))
    return None

def _drawing_resolve(name, D):
    """The block's edits resolved: the full P (preset + params), the full outline (the style's + edits), the page's face
    (the style's face keys + edits), the rows, and the head spec the build takes -- its face completed from P through
    body.face_of, so the drawing's glabInflate / eyeSize win over the style's own values (which _head_custom would
    otherwise lay over the page's parameters)."""
    HS = _head_styles(); import shaped_head as SH; IBODY = _isopod_body()
    style = D.get("style") or IBODY.DEFAULT_HEAD
    if style not in HS.STYLES: raise KeyError(f"no such head style '{style}'")
    P = schema.coerce(dict(_presets()[name], **(D.get("params") or {})), base=schema.table_defaults())
    outline = SH.outline_of(dict(dict(SH.OUTLINE, **HS.outline(style)), **{k: (v if k in ("trace", "dots") else float(v)) for k, v in (D.get("outline") or {}).items()}))
    face = dict(HS.style(style)[0], **{k: float(v) for k, v in (D.get("face") or {}).items()})
    from anatomy import head_crescent as HC
    head = dict(style=style, outline=outline, face=HC.face_of(IBODY.face_of(P, face)))   # face_of validates the keys
    rows = dict(D.get("rows") or {})
    # 9 Nov 2026: the block's rows may also carry the body's own features (domes, spike textures, tail lobes, free spines --
    # any rows.BODY_KEYS key); the per-row edits are the digit keys (or a nested "rows")
    per = {k: v for k, v in rows.items() if str(k).isdigit()}; extra = {k: v for k, v in rows.items() if not str(k).isdigit()}
    if isinstance(extra.get("rows"), dict): per.update(extra.pop("rows"))
    body = (dict(extra, **({"rows": per} if per else {}))) if rows else None
    return dict(P=P, style=style, outline=outline, face=face, rows=per, head=head, body=body)

def _drawing_block(name, q, old):
    """The page's state {"P", "outline", "face", "rows", "style"?, "doc"?} -> the stored block (edits only)."""
    HS = _head_styles(); import shaped_head as SH
    style = q.get("style") or old.get("style") or _isopod_body().DEFAULT_HEAD
    if style not in HS.STYLES: raise KeyError(f"no such head style '{style}'")
    base_P = schema.coerce(_presets()[name], base=schema.table_defaults())
    P = schema.coerce(dict(base_P, **(q.get("P") or {})), base=schema.table_defaults())
    base_out = dict(SH.OUTLINE, **HS.outline(style)); base_face = HS.style(style)[0]
    D = dict(old)
    D.update(doc=str(q.get("doc", old.get("doc", "")))[:300], schema=schema.SCHEMA_VERSION, model="isopod", style=style,
             params={k: v for k, v in P.items() if v != base_P.get(k)},
             outline={k: v for k, v in (q.get("outline") or old.get("outline") or {}).items() if v != base_out.get(k)},
             face={k: v for k, v in (q.get("face") or old.get("face") or {}).items() if v != base_face.get(k)},
             rows=(q.get("rows") if q.get("rows") is not None else old.get("rows") or {}),
             head=f"{name}-drawing", body=f"{name}-drawing", page=old.get("page") or f"/{name}", saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    _drawing_resolve(name, D)                                                               # validates every key and value
    return D

@app.get("/api/drawing/<name>")
def api_drawing(name):
    """The preset's drawing block, resolved for the page: {"preset", "drawing": the block, "full": {"P", "outline",
    "face", "rows"}, "head": the build's head spec, "body": the build's body spec}."""
    try: f, rec = _preset_record(name)
    except KeyError: return jsonify(error="no such preset"), 404
    D = rec.get("drawing")
    if not D: return jsonify(error=f"the {name} preset has no drawing block"), 404
    try: R = _drawing_resolve(name, D)
    except (KeyError, ValueError) as ex: return jsonify(error=_msg(ex)), 400
    return jsonify(preset=name, drawing=D, full=dict(P=R["P"], outline=R["outline"], face=R["face"], rows=dict(rows=R["rows"])), head=R["head"], body=R["body"])

@app.post("/api/drawing/<name>")
def api_drawing_save(name):
    """Save the page's state as the preset's drawing block: {"P": the parameters (full or partial), "outline", "face",
    "rows", "style"?, "doc"?}. Stored as edits (see above); the preset's params are left as they are. Then mirrored to
    the saved head and body <preset>-drawing (web/heads, web/bodies) so the studio can open them (?body=<name>-drawing)."""
    q = request.get_json(force=True, silent=True) or {}
    try: f, rec = _preset_record(name)
    except KeyError: return jsonify(error="no such preset"), 404
    try:
        D = _drawing_block(name, q, rec.get("drawing") or {}); R = _drawing_resolve(name, D)
        _iso_key(R["P"], R["head"], R["body"])                                              # the build's own validation (rows, head)
    except (KeyError, ValueError) as ex: return jsonify(error=_msg(ex)), 400
    rec["drawing"] = D
    with builder_lock():
        tmp = f + ".part"; json.dump(rec, open(tmp, "w"), indent=1, sort_keys=True); os.replace(tmp, f)
    mirrored = {}
    try:
        doc = f"the {name} preset's drawing block ({D['saved_at'][:10]}); its parameters live on {D['page']}"
        hrec, _ = _save_head(dict(name=D["head"], style=R["style"], outline={k: v for k, v in R["outline"].items() if k != "trace" or v}, face=R["head"]["face"], doc=doc))
        brec = _save_body(dict(name=D["body"], preset=name, head=D["head"], spec=R["body"] or {}, doc=doc))
        mirrored = dict(head=hrec["name"], body=brec["name"])
    except (KeyError, ValueError) as ex:
        mirrored = dict(error=_msg(ex))                                                     # the block is saved either way
    return jsonify(saved=D, full=dict(P=R["P"], outline=R["outline"], face=R["face"], rows=dict(rows=R["rows"])), mirrored=mirrored)

def _drawing_request(name, q):
    """The page's state (or the saved block where the page sent nothing) as /api/build's json."""
    f, rec = _preset_record(name); D = dict(rec.get("drawing") or {})
    if q.get("P") is not None: D["params"] = q["P"]
    for k in ("outline", "face", "rows", "style"):
        if q.get(k) is not None: D[k] = q[k]
    R = _drawing_resolve(name, D)
    return dict(P=R["P"], joint="isopod", head=R["head"], body=R["body"])

@app.post("/api/drawing/<name>/build")
def api_drawing_build(name):
    """Build the page's state through /api/build (the head spec completed here): {"P", "outline", "face", "rows",
    "preview"?, "peek"?} -> the build manifest (parts with .stl links, print checks, key for /api/stl/<key>)."""
    q = request.get_json(force=True, silent=True) or {}
    try: req = _drawing_request(name, q)
    except KeyError as ex: return jsonify(error=_msg(ex)), 404
    except ValueError as ex: return jsonify(error=_msg(ex)), 400
    req.update(preview=bool(q.get("preview")), peek=bool(q.get("peek")), live=q.get("live"))   # live: a /grow page's token (web/grow.py)
    with app.test_request_context(json=req): return api_build()

@app.post("/api/drawing/<name>/sheet")
def api_drawing_sheet(name):
    """The blueprint sheet of the page's state (built first if need be): {"P", "outline", "face", "rows", "cmap"?} -> {"url"}."""
    q = request.get_json(force=True, silent=True) or {}
    try: req = _drawing_request(name, q)
    except KeyError as ex: return jsonify(error=_msg(ex)), 404
    except ValueError as ex: return jsonify(error=_msg(ex)), 400
    req.update(cmap=q.get("cmap", "none"), light=bool(q.get("light")))
    with app.test_request_context(json=req): return api_sheet()

@app.get("/agnostid")
def agnostid_page(): return send_file(os.path.join(ROOT, "web", DRAWING_PAGES["agnostida"]))   # the agnostid's own plan editor (8 Nov 2026)

STATIC = os.path.join(ROOT, "web", "static")                                            # self-hosted libraries (p5.min.js)
@app.get("/static/<path:name>")
def static_file(name): return send_from_directory(STATIC, name)

def _diagram_json(d):
    """shaped_head.diagram's arrays as rounded lists (None stays None)."""
    import numpy as np
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray): out[k] = np.round(v, 4).tolist()
        elif isinstance(v, dict): out[k] = {kk: ([round(float(x), 4) for x in vv] if isinstance(vv, (tuple, list)) else vv) for kk, vv in v.items()}
        else: out[k] = v
    return out

@app.route("/api/head_diagram", methods=["GET", "POST"])
def api_head_diagram():
    """The head editor's drawing. GET ?style=<name> gives a style's resolved outline + face and its diagram;
    POST {"style", "outline": {edits}, "face": {edits}} redraws with the edits on top (about 0.2 s: the same Shape
    and head_crescent functions the solid is built from, so what is drawn is what builds). The answer carries the
    resolved outline and face, the diagram polylines (plan right half, glabella, eye, brim, boss, section, profile,
    all in half-width units), the handle positions, which keys each handle drags, and the defaults."""
    HS = _head_styles(); import shaped_head as SH; from anatomy import head_crescent as HC
    spec = request.get_json(force=True, silent=True) or {} if request.method == "POST" else {"style": request.args.get("style", "crescent")}
    try:
        h = _head_custom(spec)
        d = SH.diagram(h["outline"], h["face"])
    except (KeyError, ValueError) as ex:
        return jsonify(error=str(ex)[:200]), 400
    face_full = HC.face_of(h["face"])
    return jsonify(style=h["style"], base=h["base"], saved=h["saved"], outline=h["outline"], face=face_full, id=h["id"], diagram=_diagram_json(d),
                   handles=SH.HANDLES, outline_defaults=SH.OUTLINE, face_defaults=HC.FACE,
                   styles=[dict(name=n, doc=s.get("doc", ""), p=s.get("p", 0), params=s.get("params", {})) for n, s in HS.STYLES.items()],
                   saved_heads=[dict(name=n, style=r.get("style") or "crescent", doc=r.get("doc", "")) for n, r in _saved_heads().items()])

@app.get("/loading.gif")
def loading_gif(): return send_file(os.path.join(ROOT, "web", "loading.gif"))

@app.get("/api/progress")
def api_progress(): return jsonify(dict(PROGRESS, builder=builder_status(), builds=builds_status()))   # legacy done/total + the single-lock holder + the concurrent build manager's active jobs (key, held_s, idle_s, waiters)

# eye configurations offered as a single dropdown in the head cell, built from the schema's own CHARACTERS bundles
EYE_TYPES = ["holochroalEyes", "schizochroalEyes", "pelagicEyes", "stalkedEyes", "eyesLost"]

# the morphological characters (schema.CHARACTERS) as selectable "features", each tagged with the 3x3 cell its
# parameters live in (so the picker can sit in the right cell). The cell is the most common cell among the set's params.
_PARAM_CELL = {}
for _cid, _c in schema.CELLS.items():
    for _k in list(_c.get("primary", [])) + list(_c.get("more", [])): _PARAM_CELL.setdefault(_k, _cid)
def _char_cell(ch):
    from collections import Counter
    cells = [_PARAM_CELL[k] for k in ch["set"] if k in _PARAM_CELL]
    return Counter(cells).most_common(1)[0][0] if cells else "a1"
def _characters_list():
    return [dict(key=k, name=c["name"], set=c["set"], cell=_char_cell(c)) for k, c in schema.CHARACTERS.items()]

@app.get("/api/head_styles")
def api_head_styles():
    """The head styles for the page's picker: name, what it is, the guide page, and the parameter values it sets."""
    HS = _head_styles()
    saved = [dict(name=n, doc=f"saved head, from {d.get('style') or 'crescent'}" + (f": {d['doc']}" if d.get("doc") else ""), p=0,
                  params=HS.STYLES.get(d.get("style") or "", {}).get("params", {}), saved=True, style=d.get("style") or "crescent") for n, d in _saved_heads().items()]
    return jsonify([dict(name=n, doc=s.get("doc", ""), p=s.get("p", 0), params=s.get("params", {})) for n, s in HS.STYLES.items() if n == "plain"] +
                   [dict(name="crescent", doc="the print kit's crescent, on the isopod head piece (the default until 20 Oct 2026)", p=0, params={})] +
                   [dict(name=n, doc=s.get("doc", ""), p=s.get("p", 0), params=s.get("params", {})) for n, s in HS.STYLES.items() if n != "plain"] + saved)

@app.get("/api/heads")
def api_heads():
    """The saved heads (the head editor's "save"): name, the guide style each rests on, its edits, when it was saved."""
    return jsonify([dict(name=n, style=d.get("style") or "crescent", outline=d.get("outline") or {}, face=d.get("face") or {},
                         doc=d.get("doc", ""), saved_at=d.get("saved_at")) for n, d in _saved_heads().items()])

@app.post("/api/heads")
def api_heads_save():
    """Save a head: {"name", "style", "outline": {edits}, "face": {edits}, "doc"?}. `style` may be a guide style, the
    crescent, or another saved head (then it is flattened: the stored record rests on the guide style). The name is
    [A-Za-z][A-Za-z0-9_-]{0,39} and must not be a guide style's. Re-saving a name replaces it."""
    spec = request.get_json(force=True, silent=True) or {}
    try: rec, hid = _save_head(spec)
    except (KeyError, ValueError) as ex: return jsonify(error=_msg(ex)), 400
    return jsonify(saved=rec, id=hid)

def _save_head(spec):
    """The head editor's save, shared with the drawing block (8 Nov 2026): the record stored and the resolved head's id.
    Raises ValueError (name) or KeyError / ValueError (the spec, from _head_custom)."""
    name = str(spec.get("name", "")).strip()
    if not _HEAD_NAME.match(name): raise ValueError("name: letters, digits, _ and -, 1 to 40 characters, starting with a letter")
    if name == "crescent" or name in _head_styles().STYLES: raise ValueError(f"'{name}' is a guide style's name")
    h = _head_custom(spec)
    # store the edits against the guide style, flattened (a head saved from a saved head rests on the same guide style)
    HS = _head_styles(); from anatomy import head_crescent as HC
    base_out = HS.outline(h["base"])
    import shaped_head as SH
    o_edits = {k: v for k, v in h["outline"].items() if v != dict(SH.OUTLINE, **base_out).get(k)}   # a trace survives: no base has one
    base_face = _head_custom({"style": h["base"]})["face"]
    f_edits = {k: v for k, v in h["face"].items() if v != base_face.get(k)}
    f_edits.update({k: HC.FACE[k] for k in base_face if k not in h["face"]})   # an edit back to the crescent's own value is an edit too
    rec = dict(name=name, style=h["base"], outline=o_edits, face=f_edits, doc=str(spec.get("doc", ""))[:200], saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(HEADS, exist_ok=True); tmp = os.path.join(HEADS, name + ".json.part")
    json.dump(rec, open(tmp, "w"), indent=1); os.replace(tmp, os.path.join(HEADS, name + ".json"))
    return rec, h["id"]

@app.post("/api/heads/import")
def api_heads_import():
    """20 Oct 2026: a TriloMorph-protocol landmark file (tpsDig .tps or StereoMorph .txt, Serra et al. 2023: 16 cephalic landmarks
    and the anterior / posterior margin curves) -> a head spec for the editor {style, outline (with trace + spine), face, doc}.
    The file comes as the request body (text) or as the form field "file"; ?name= gives the head a name without saving it.
    Nothing is stored: the page loads the spec and the user saves it like any other head."""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("trilomorph_import", os.path.join(ROOT, "scripts", "trilomorph_import.py"))
    TI = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(TI)
    f = request.files.get("file"); raw = f.read() if f else request.get_data()
    if not raw or len(raw) > 4_000_000: return jsonify(error="a .tps or StereoMorph .txt file, under 4 MB"), 400
    import tempfile
    text = raw.decode("utf-8", errors="ignore"); kind = "tps" if text.lstrip().upper().startswith("LM=") else "txt"
    with tempfile.NamedTemporaryFile("w", suffix="." + kind, delete=False, encoding="utf-8") as t: t.write(text); path = t.name
    try:
        rec = TI.read_tps(path) if kind == "tps" else TI.read_txt(path)
        if not rec or not rec.get("lm"): return jsonify(error="no landmarks found: the file must follow the TriloMorph protocol (LM1-LM16 and the margin curves)"), 400
        h = TI.head_from(rec)
        import shaped_head as SH; SH.outline_of(h["outline"])
    except (ValueError, KeyError) as ex:
        return jsonify(error=f"could not read a head from this file: {str(ex)[:160]}"), 400
    finally:
        try: os.remove(path)
        except OSError: pass
    src = (f.filename if f else request.args.get("name") or "landmarks")
    return jsonify(style="plain", outline=h["outline"], face=h["face"], blind=h["blind"], landmarks=len(rec["lm"]), curves=sorted(rec["curves"]),
                   doc=f"landmarked in tpsDig / StereoMorph with the TriloMorph protocol (Serra et al. 2023); file {os.path.basename(src)[:60]}")

@app.delete("/api/heads/<name>")
def api_heads_delete(name):
    if not _HEAD_NAME.match(name) or name not in _saved_heads(): return jsonify(error="no such saved head"), 404
    os.remove(os.path.join(HEADS, name + ".json")); return jsonify(deleted=name)

@app.get("/api/schema")
def api_schema():
    eye_types = [dict(key=k, name=schema.CHARACTERS[k]["name"], set=schema.CHARACTERS[k]["set"]) for k in EYE_TYPES]
    return jsonify(dict(version=schema.SCHEMA_VERSION, instrument=I.INSTRUMENT_VERSION, params=_params_meta(), cells=schema.CELLS,
                        vertical_spines=schema.VERTICAL_SPINES, presets=sorted(_presets()), default=schema.DEFAULT_PRESET,
                        eye_types=eye_types, characters=_characters_list(),
                        colormaps=["magma", "viridis", "twilight", "inferno", "cividis", "gray"]))

@app.post("/api/tps")
def api_tps():
    """The TriloMorph landmark protocol (Serra et al. 2023) for the current specimen as a TPS file, read off the head and
    tail plans (landmarks.py). ?part=C (cephalon, default) or P (pygidium); their shapRead() wants one part per file."""
    import landmarks as LM
    body = request.get_json(force=True); part = "P" if str(body.get("part", request.args.get("part", "C"))).upper().startswith("P") else "C"
    P, _ = schema.coerce_report(body.get("P", {}), base=schema.table_defaults())
    h = schema.param_hash(P)
    return app.response_class(LM.tps_string([(h, P)], part), mimetype="text/plain",
                              headers={"Content-Disposition": f'attachment; filename="trilobite_{h}_{part}.tps"'})

_PRESET_CHARS = None
@app.post("/api/classify")
def api_classify():
    """The morphological characters the current animal expresses (schema.characters), and the order whose character
    set it most resembles (max Jaccard overlap). Cheap — no geometry — so the page can call it live as you edit."""
    global _PRESET_CHARS
    P = request.get_json(force=True).get("P", {})
    ch = schema.characters(P); cur = set(ch)
    if _PRESET_CHARS is None:
        _PRESET_CHARS = {n: set(schema.characters(pp)) for n, pp in _presets().items()}
    best, best_score = None, 0.0
    for n, pc in _PRESET_CHARS.items():
        union = len(cur | pc) or 1; score = len(cur & pc) / union
        if score > best_score: best, best_score = n, score
    return jsonify(characters=[dict(key=k, name=schema.CHARACTERS[k]["name"]) for k in ch],
                   nearest=best if best_score > 0 else None, nearest_score=round(best_score, 2))

_EARTH_SITES = None
@app.get("/api/earth/site/<path:sid>")
def api_earth_site(sid):
    """One fossil locality on the tree page's globe, with its detail (assets/earth/fossils/sites_full.json.gz, built by
    scripts/earth/build_globe.py). Loaded on first use."""
    global _EARTH_SITES
    if _EARTH_SITES is None:
        import gzip
        path = os.path.join(ROOT, "assets", "earth", "fossils", "sites_full.json.gz")
        if not os.path.exists(path): return jsonify(error="no fossil data on this server"), 404
        with gzip.open(path, "rt", encoding="utf-8") as f: _EARTH_SITES = {r["id"]: r for r in json.load(f)}
    r = _EARTH_SITES.get(sid)
    if r is None: return jsonify(error="unknown locality"), 404
    keep = ("id", "src", "name", "place", "cc", "interval", "max_ma", "min_ma", "formation", "group", "member", "environment",
            "lithology", "lagerstatte", "museum", "dataset", "datasetKey", "institution", "n", "genera", "age_from", "license", "uncertainty_m")
    out = {k: r[k] for k in keep if r.get(k) not in (None, "")}
    out["taxa"] = r.get("taxa", [])[:40]; out["refs"] = r.get("refs", [])[:5]; out["types"] = r.get("types", [])[:10]
    return jsonify(out)

@app.get("/api/preset_chars")
def api_preset_chars():
    """For the tree page: the characters each preset's own parameters express (schema.characters), so an option
    button can tell a lineage whose model already shows the feature from one that only inherits it on the tree."""
    return jsonify({n: schema.characters(pp) for n, pp in _presets().items()})

@app.get("/api/preset/<name>")
def api_preset(name):
    P = _presets().get(name) if request.args.get("raw") else _studio_params(name)   # ?raw=1: the file's params alone (the instrument's)
    if P is None: return jsonify(error="no such preset"), 404
    return jsonify(schema.coerce(P, base=schema.table_defaults()))

def _kinematics(P):
    return dict(hinge_z=PIN.hinge_z(P), offsets=PIN.joint_offsets(P), names=I.part_names(P))

import contextvars
_SYNC_BUILD = contextvars.ContextVar("trilo_sync_build", default=False)   # set while the server builds for itself (the sheet)
KEEPALIVE_S = 5.0

def _keepalive(work):
    """10 Nov 2026: a long build answered without a timeout. The site's tunnel drops any request whose answer has not
    STARTED within ~100 s (it then sends the browser its own HTML error page, which the studio could not read as JSON),
    and a hand-sized build of a spiny animal can take longer. The work runs in a thread; the answer starts at once and
    sends a space every KEEPALIVE_S seconds until the build is done, then the manifest. Leading spaces are valid JSON,
    so the pages read it exactly as before. A build that fails says so in the JSON ("error", build_notes; no parts) --
    the status line is already sent by then. If the browser goes away the build still finishes and is cached."""
    import threading
    res = {}
    def run():
        try: res["r"] = work()
        except Exception as ex: res["r"] = (500, json.dumps(dict(parts=[], error=f"build failed: {str(ex)[:200]}", build_notes=[("isopod", "build failed", str(ex)[:200])])))
    th = threading.Thread(target=run, daemon=True); th.start()
    def gen():
        yield " "
        while True:
            th.join(KEEPALIVE_S)
            if not th.is_alive(): break
            yield " "
        yield res["r"][1]
    r = app.response_class(gen(), mimetype="application/json")
    r.headers["X-Accel-Buffering"] = "no"; r.headers["Cache-Control"] = "no-store"
    return r

@app.post("/api/build")
def api_build():
    """Print geometry: every part at the printed stop bevel (P['maxAngle']), one GLB each, cached by parameter hash."""
    body = request.get_json(force=True)
    P, notes = schema.coerce_report(body.get("P", {}), base=schema.table_defaults())
    _record_point(P)                                       # log this animal's hash + prism coords (31 Oct 2026); deduped, no mesh
    joint = body.get("joint", "isopod")                    # "isopod" = the default (isopod model); "pin" = measured; "flexi"/"ball" = print joints
    fill = float(body.get("fill", 0.0) or 0.0)              # pin builds only: thicken the shell for printing (mm), print-only
    if joint == "isopod":
        head = _head_style(body.get("head"))                # a head style (isopod_model/head_styles.py), or None = the crescent
        try: bspec = _body_spec(body.get("body"))           # a rows-model body (the body editor): a spec or a saved name
        except KeyError as ex: return jsonify(error=str(ex)), 404
        preview = bool(body.get("preview"))                 # 25 Oct 2026: the pieces as drawn, no joint clearances -- the viewer's first look, in seconds
        try: rad = None if preview else _curl_radius(body.get("body")); key = _iso_key(P, head, bspec, rad) + ("-preview" if preview else ""); problems = _iso_problems(P, head, bspec)   # the isopod model has its own builder-source hash;
        except (KeyError, ValueError) as ex: return jsonify(error=f"body or head spec: {str(ex)[:200]}"), 400   # resolving validates (bounds, keys)
        if problems: return jsonify(error="cannot build: " + "; ".join(problems)[:400]), 400
        folder = os.path.join(CACHE, key); manifest = os.path.join(folder, "manifest.json")
        n_parts = _iso_n_parts(P, bspec)                    # head + the body's printed pieces + tail (fused rows count once)
        PROGRESS.update(done=0, total=n_parts)
        if os.path.exists(manifest):
            PROGRESS.update(done=n_parts); return send_file(manifest)
        if body.get("peek"): return jsonify(pending=True)          # 25 Oct 2026: the viewer asks first; a cached build is shown at once, no preview
        def work():
            """The build itself -> (HTTP status, the manifest's JSON text); built in a worker process (the build manager)."""
            live = body.get("live") if (GROW.valid(body.get("live")) and not preview) else None   # 10 Dec 2026: /grow watches this build (web/grow.py)
            if os.path.exists(manifest):                            # built while we waited: the page replays it from the manifest
                if live: GROW.start(live, key); GROW.event(live, "cached")
                PROGRESS.update(done=n_parts); return 200, open(manifest, encoding="utf-8").read()
            return run_isopod_build(key, folder, dict(P=P, head=head, body=(dict(bspec or {}, curl_radius=rad) if rad else bspec), preview=preview, live=live), live, notes)   # 11 Dec 2026: the radius rides with the body to the worker
        if _SYNC_BUILD.get():                                     # called from inside the server (the sheet): wait for it here
            st, txt = work(); return app.response_class(txt, status=st, mimetype="application/json")
        return _keepalive(work)                                    # 10 Nov 2026: the answer starts at once and the build finishes behind it
    jtag = ("" if joint == "pin" else f"-{joint}") + (f"-fill{fill:g}" if fill > 0.05 and joint == "pin" else "")  # pin stays untagged (matches the sheet key)
    key = schema.param_hash(P) + "-b" + BUILD_SIG + jtag   # params + builder-source hash: a code change never serves stale parts
    folder = os.path.join(CACHE, key); manifest = os.path.join(folder, "manifest.json")
    n_parts = int(P["segCount"]) + 2
    PROGRESS.update(done=0, total=n_parts)
    if os.path.exists(manifest):
        PROGRESS.update(done=n_parts); return send_file(manifest)
    with builder_lock():
        if os.path.exists(manifest):
            PROGRESS.update(done=n_parts); return send_file(manifest)
        t0 = time.time(); os.makedirs(folder, exist_ok=True); bnotes = []; out = []
        JM = joints.get(joint)                                          # the joint module: pin (measured) or a print joint
        if fill > 0.05 and JM.MEASURED:
            import printfill as F
            builders = [("head", lambda: F.cephalon(P, fill))] + [(f"seg{i}", (lambda i=i: F.segment(P, i, fill))) for i in range(int(P["segCount"]))] + [("tail", lambda: F.pygidium(P, fill))]
        else:
            builders = assemble.builders(P, JM, notes=bnotes)
        clean = getattr(JM, "clean", lambda m: m)
        if not JM.MEASURED: PROGRESS.update(total=n_parts + 1)          # + the overhang pass (restore), which needs every part
        built = []
        for name, fn in builders:
            try:
                built.append((name, clean(fn()), None))                 # drop ghost shells + thin border flakes (< 5 mm3 or < 0.5 mm)
            except Exception as ex:
                built.append((name, None, str(ex)[:120]))
            PROGRESS.update(done=len(built))
        overhangs = None
        if not JM.MEASURED and all(m is not None for _, m, _ in built):
            try:                                                        # put back the spines/arms the joint trim removed,
                overhangs = []                                          # cleared against every later part through the curl
                fixed = assemble.restore(P, [m for _, m, _ in built], JM, report=overhangs)
                built = [(nm, f, None) for (nm, _, _), f in zip(built, fixed)]
            except Exception as ex:
                bnotes.append(("print", "overhangs not restored", str(ex)[:120])); overhangs = None
            PROGRESS.update(done=n_parts + 1)
        for name, m, err in built:
            if err is not None:
                out.append(dict(name=name, error=err)); continue
            m.export(os.path.join(folder, f"{name}.glb")); m.export(os.path.join(folder, f"{name}.stl"))
            out.append(dict(name=name, url=f"/files/{key}/{name}.glb", stl=f"/files/{key}/{name}.stl", bodies=len(__import__("mesh").bodies(m)), watertight=bool(m.is_watertight), volume=round(m.volume, 1)))
        man = dict(key=key, parts=out, kinematics=_kinematics(P), print=I.print_validity(P), schema_notes=notes, build_notes=bnotes,
                   build_seconds=round(time.time() - t0, 1), schema=schema.SCHEMA_VERSION, joint=joint, fill_mm=fill)
        if not JM.MEASURED:
            man["overhangs"] = overhangs; pv = JM.pivot(P)
            man["print_joint"] = dict(pivot_z=pv["z"], pivot_y_beyond_joint=pv["y_beyond_plane"], scale=pv.get("scale", 1.0), gaps=pv.get("gaps"))
        json.dump(P, open(os.path.join(folder, "params.json"), "w")); json.dump(man, open(manifest, "w")); _evict()
        return jsonify(man)

@app.post("/api/measure")
def api_measure():
    """The instrument: fixed measurement bevel, probe, sweep. Synchronous (~30 s); the page shows the wait."""
    P, notes = schema.coerce_report(request.get_json(force=True).get("P", {}), base=schema.table_defaults())
    return jsonify(_measure(P, notes, "site"))

def _measure(P, notes, source):
    """Run the instrument on P (one at a time), remember the reading for the sheet, and record the animal. The page
    and the agent interface (web/agent.py) both measure through here."""
    _record_point(P)                                       # the measured animal is a prism point too (31 Oct 2026)
    with builder_lock():
        r, B = I.read(P)
    r = {k: v for k, v in r.items() if k not in ("scan_trace",)}
    r.update(kinematics=_kinematics(P), schema_notes=notes)
    MEASURED[schema.param_hash(P)] = json.loads(json.dumps(r, default=str))
    RECORDER.record(schema.coerce(P), MEASURED[schema.param_hash(P)], schema.SCHEMA_VERSION, I.INSTRUMENT_VERSION, schema.param_hash(P), source=source)   # one line per distinct animal, kept and sent on (web/recorder.py)
    return MEASURED[schema.param_hash(P)]

@app.post("/api/sheet")
def api_sheet():
    """The blueprint sheet (A3, blueprint.sheet) for the current parameters: the flat animal from the cached build, the
    last instrument reading for these parameters if there is one (with the animal enrolled to its stop superimposed)."""
    import trimesh, blueprint
    body = request.get_json(force=True)
    cmap = body.get("cmap", "none")
    if cmap not in blueprint.CMAPS and cmap != "none": cmap = "none"   # 'none' = black & white blueprint (default)
    light = bool(body.get("light"))                                # 24 Nov 2026: dark-on-paper sheet, cached beside the dark one
    lt = "_light" if light else ""
    if body.get("joint") == "isopod":                              # the isopod model has its own sheet (ball joints, crescent head, print-in-place)
        P, notes = schema.coerce_report(body.get("P", {}), base=schema.table_defaults())
        try: head = _head_style(body.get("head")); bspec = _body_spec(body.get("body")); rad = _curl_radius(body.get("body")); key = _iso_key(P, head, bspec, rad)
        except (KeyError, ValueError) as ex: return jsonify(error=f"body or head spec: {str(ex)[:200]}"), 400
        rt = f"_r{int(round(rad * 100))}" if rad else ""            # 11 Dec 2026: one sheet per radius of curvature, all on the same build
        folder = os.path.join(CACHE, key); manifest = os.path.join(folder, "manifest.json")
        if not os.path.exists(manifest):
            tok = _SYNC_BUILD.set(True)
            try:
                with app.test_request_context(json={"P": P, "joint": "isopod", "head": head, "body": (dict(bspec or {}, curl_radius=rad) if rad else bspec)}): api_build()
            finally: _SYNC_BUILD.reset(tok)
        if not os.path.exists(manifest): return jsonify(error="the build failed; nothing to draw"), 500   # a refused build leaves no manifest
        man = json.load(open(manifest)); png = os.path.join(folder, f"sheet_isopod_{cmap}{lt}{rt}_{SHEET_SIG}.png")   # cache per colormap (+ light) + blueprint-source hash
        if os.path.exists(png) and os.path.getsize(png) > 2048: return jsonify(url=f"/files/{key}/"+os.path.basename(png), measured=False)   # a truncated cache PNG (from an interrupted render) is re-drawn, not served broken
        with builder_lock(label="sheet " + key):
            parts = [p for p in man.get("parts", []) if "error" not in p]
            if not parts: return jsonify(error="isopod build failed — no parts to draw"), 500
            meshes = [trimesh.load(os.path.join(folder, f"{p['name']}.stl")) for p in parts]
            IB = _isopod_body(); kin = man.get("kinematics", {})
            info = dict(names=[p["name"] for p in parts], pivots=kin.get("pivots", []), curl_radius_mm=_radius_print(P, bspec, rad, kin.get("pivots", [])), curl_stops=kin.get("stops"),
                        params=key, schema=man.get("schema", ""), build_seconds=man.get("build_seconds"),
                        volumes=[p.get("volume") for p in parts], meta=[dict(bodies=p.get("bodies"), watertight=p.get("watertight")) for p in parts],
                        checks=man.get("print", {}), head=man.get("head"), body=man.get("body"),   # the editors' specs, as the manifest records them
                        eye=kin.get("eye"),                                                     # the eye as built (print mm), for the lens drawing
                        kit=kin.get("kit"),                                                     # 10 Nov 2026: the joint kit as printed (x the isopod's)
                        date=time.strftime("%Y-%m-%d"))
            blueprint.isopod_sheet(meshes, P, info, png, cmap=cmap, light=light)
        return jsonify(url=f"/files/{key}/"+os.path.basename(png), measured=False)
    P, notes = schema.coerce_report(body.get("P", {}), base=schema.table_defaults())
    phash = schema.param_hash(P); key = phash + "-b" + BUILD_SIG   # the sheet draws the default (pin) build; key must match api_build's
    folder = os.path.join(CACHE, key); manifest = os.path.join(folder, "manifest.json")
    if not os.path.exists(manifest):
        with app.test_request_context(json={"P": P, "joint": "pin"}): api_build()   # the sheet draws the pin build; be explicit now the default is isopod
    man = json.load(open(manifest)); meas = MEASURED.get(phash)   # MEASURED is keyed by the plain param hash (set in /api/measure)
    tag = "measured" if meas else "flat"; png = os.path.join(folder, f"sheet_{tag}_{cmap}{lt}_{SHEET_SIG}.png")   # cache per colormap (+ light) + blueprint-source hash
    if os.path.exists(png) and os.path.getsize(png) > 2048: return jsonify(url=f"/files/{key}/"+os.path.basename(png), measured=bool(meas))   # a truncated cache PNG (interrupted render) is re-drawn, not served broken
    with builder_lock():
        names = [p["name"] for p in man["parts"] if "error" not in p]
        meshes = [trimesh.load(os.path.join(folder, f"{n}.stl")) for n in names]
        # parts are built in their own frames (front hinge at y = 0): place them at rest before drawing
        mats0 = joints.get(man.get("joint", "pin")).transforms_deg(P, 0.0)
        flat = trimesh.util.concatenate([mm.copy().apply_transform(T) for mm, T in zip(meshes, mats0)])
        m = dict(meas or {}); m.setdefault("limited_by", "not measured"); m.setdefault("enroll_class", "—")
        m.update(hinge_z=round(PIN.hinge_z(P), 2), pitch=round(PIN.joint_offsets(P)[1], 2), knuckle=round(PIN.hinge_width(P) / int(P["nKnuckles"]) - P["clearance"], 2),
                 e_max=m.get("v1_equivalent_e_max", "—"), params=phash, print_valid=man["print"]["print_valid"])
        enrolled = None
        if meas and meas.get("theta_joint_deg") is not None:
            mats = I.transforms_deg(P, float(meas["theta_joint_deg"]))
            enrolled = trimesh.util.concatenate([mm.copy().apply_transform(T) for mm, T in zip(meshes, mats)])
        blueprint.sheet(flat, P, m, png, enrolled=enrolled, cmap=cmap, light=light)
    return jsonify(url=f"/files/{key}/"+os.path.basename(png), measured=bool(meas))

def _cleared_pieces(folder, man):
    """The build's isopod pieces with the joint-clearance cut (clearance.open_tight) applied, cached as <name>.cut.stl
    and reused. 8 Dec 2026: the cut is slow (~1 min) and is deferred off the interactive build; it runs HERE (download /
    coupon), once, under LOCK (the box has one job's worth of RAM). The download STL and the coupon both read these, so
    the coupon matches the print. Returns (pieces, names, report). RAISES on failure -- the caller must refuse rather
    than serve an un-cut (welded) print."""
    import trimesh
    parts = [p for p in man["parts"] if "error" not in p]
    names = [p["name"] for p in parts]
    cut_paths = [os.path.join(folder, p["name"] + ".cut.stl") for p in parts]
    rep_path = os.path.join(folder, "cleared.json")

    def _load():
        pieces = [trimesh.load(cp, process=False) for cp in cut_paths]
        rep = json.load(open(rep_path)) if os.path.exists(rep_path) else None
        return pieces, names, rep

    if all(os.path.exists(cp) for cp in cut_paths):
        return _load()
    with builder_lock(label="cut " + os.path.basename(folder)):                       # one cut at a time (RAM); recheck in case another request just did it
        if all(os.path.exists(cp) for cp in cut_paths):
            return _load()
        import clearance as CL
        raw = [trimesh.load(os.path.join(folder, p["name"] + ".stl")) for p in parts]
        kit = float(man.get("kinematics", {}).get("kit", 1.0))
        pieces, rep = CL.open_tight(raw, names, _isopod_body().ISO_CLEAR * kit)
        for cp, m in zip(cut_paths, pieces):                                # cache each cut piece (atomic), unchanged ones included
            tmp = cp + ".part"; m.export(tmp, file_type="stl"); os.replace(tmp, cp)
        json.dump(rep, open(rep_path, "w"), default=str)
        _record_clearance_validity(folder, man, rep, _isopod_body().ISO_CLEAR * kit)   # the gap/severed checks now live at download (see note)
    return pieces, names, rep


def _record_clearance_validity(folder, man, rep, gap):
    """8 Dec 2026: the gap and severed-anatomy checks read the clearance result. That result is now produced only at
    download (open_tight above), so these checks no longer run at build time and the manifest's print_valid went up
    WITHOUT them. Fold them in here and rewrite the manifest, so the badge tells the truth once the cut has run."""
    pr = dict(man.get("print") or {})
    gap_min = (rep or {}).get("min_gap")
    gap_ok = gap_min is None or gap_min >= 0.85 * gap
    tight = [f"{p['a']} and {p['b']} stay {p['was']:.2f} mm apart: the clearance could not open them" for p in (rep or {}).get("pairs", []) if not p.get("gave")]
    pr["min_gap_mm"] = gap_min
    pr["clearance_ran"] = True                                              # the badge can say the cut + its checks have run
    pr["print_valid"] = bool(pr.get("print_valid")) and gap_ok and not tight
    notes = [n for n in pr.get("notes", []) if not n.startswith("joint clearances are cut when you download")]
    pr["notes"] = notes + _gap_notes(rep, gap) + tight
    man["print"] = pr
    tmp = os.path.join(folder, "manifest.json.part"); json.dump(man, open(tmp, "w"), default=str); os.replace(tmp, os.path.join(folder, "manifest.json"))


def _send_stl(path, download_name):
    """Serve an STL as an attachment, gzip-encoded when the client accepts it (every browser does). STL compresses ~2.3x,
    so the ~30 MB odontopleurid download ships ~13 MB over the tunnel; the browser inflates it transparently and the saved
    file is the raw .stl. The .gz is cached beside the file. A client that does NOT send Accept-Encoding: gzip (a slicer
    fetching the URL directly, curl without --compressed) still gets the plain STL, so nothing is broken for them."""
    if "gzip" not in request.headers.get("Accept-Encoding", ""):
        return send_file(path, as_attachment=True, download_name=download_name, mimetype="model/stl")
    gz = path + ".gz"
    if not os.path.exists(gz) or os.path.getmtime(gz) < os.path.getmtime(path):
        import gzip as _gz, shutil as _sh
        tmp = gz + ".part"
        with open(path, "rb") as fi, _gz.open(tmp, "wb", compresslevel=6) as fo: _sh.copyfileobj(fi, fo)
        os.replace(tmp, gz)
    r = send_file(gz, as_attachment=True, download_name=download_name, mimetype="model/stl", conditional=False)   # no range: a partial gzip stream will not inflate
    r.headers["Content-Encoding"] = "gzip"
    return r


@app.get("/api/stl/<key>/prepare")
def api_stl_prepare(key):
    """8 Dec 2026: run the slow joint-clearance cut behind a keepalive, so the browser's download GET (which cannot carry
    keepalive spaces -- it is a binary file) then finds the cut cached and returns at once, under the tunnel's ~100 s.
    The page calls this before GET /api/stl/<key>. {ready: true} | {error}."""
    if not _CACHE_KEY.fullmatch(key) or not os.path.exists(os.path.join(CACHE, key, "manifest.json")): return jsonify(error="no such build"), 404
    folder = os.path.join(CACHE, key); man = json.load(open(os.path.join(folder, "manifest.json")))
    if man.get("joint") != "isopod": return jsonify(ready=True)             # only the isopod model has a deferred cut
    def work():
        try:
            _cleared_pieces(folder, man)
            try: pr = json.load(open(os.path.join(folder, "manifest.json"))).get("print")   # 10 Dec 2026: the checks as rewritten by the cut, so the page can refresh its badge
            except Exception: pr = None
            return 200, json.dumps(dict(ready=True, print=pr), default=str)
        except Exception as ex:
            return 500, json.dumps(dict(error=f"the joint-clearance cut failed; this print would be welded shut: {str(ex)[:160]}"))
    return _keepalive(work)


@app.get("/api/stl/<key>")
def api_stl(key):
    """One combined flat STL of the cached build — the download."""
    import trimesh
    if not _CACHE_KEY.fullmatch(key) or not os.path.exists(os.path.join(CACHE, key, "manifest.json")): return jsonify(error="no such build"), 404
    folder = os.path.join(CACHE, key); man = json.load(open(os.path.join(folder, "manifest.json")))
    out = os.path.join(folder, "flat.stl")
    if not os.path.exists(out):
        P = schema.coerce(json.load(open(os.path.join(folder, "params.json")))) if os.path.exists(os.path.join(folder, "params.json")) else None
        idx = [k for k, p in enumerate(man["parts"]) if "error" not in p]
        meshes = [trimesh.load(os.path.join(folder, f"{man['parts'][k]['name']}.stl")) for k in idx]
        if man.get("joint") == "isopod":
            try:                                                           # 8 Dec 2026: the clearance cut is deferred from the build to here (cached, under LOCK)
                meshes, _, _ = _cleared_pieces(folder, man)
            except Exception as ex:                                        # a failed cut would ship a WELDED print -- refuse it, do not serve the un-cut mesh
                return jsonify(error=f"the joint-clearance cut failed, so this print would be welded shut; rebuild or adjust this animal ({str(ex)[:160]})"), 500
            whole = trimesh.util.concatenate(meshes)                       # isopod parts are already in one frame at print mm
        else:
            JM = joints.get(man.get("joint", "pin"))
            mats0 = JM.transforms_deg(P, 0.0) if P is not None else [__import__("numpy").eye(4)] * len(man["parts"])
            whole = trimesh.util.concatenate([mm.copy().apply_transform(mats0[k]) for mm, k in zip(meshes, idx)])
            if P is not None and hasattr(JM, "model_scale"):
                whole.apply_scale(JM.model_scale(P))                       # scale the print to the joint's native (isopod) size
        V = whole.vertices                                                 # refuse a file a slicer would read as enormous
        if not __import__("numpy").isfinite(V).all() or (V.max(0) - V.min(0)).max() > 800:   # 800: the ball joint scales to isopod size
            return jsonify(error="export failed its size check (non-finite or > 800 mm); rebuild this animal"), 500
        tmp = out + ".part"; whole.export(tmp, file_type="stl"); os.replace(tmp, out)   # never serve a half-written file
    return _send_stl(out, f"trilobite_{key}.stl")

@app.get("/api/coupon/<key>")
def api_coupon(key):
    """27 Nov 2026: a test strip of a built isopod-model animal -- the rear of its head, its first segment and its second, cut
    to the joint kit's width (isopod_model/coupon.py), in print mm. The same balls, sockets, lips and gaps as the whole
    print, in a fraction of the time: print it first, and if its two joints move the animal's will."""
    folder = os.path.join(CACHE, key) if _CACHE_KEY.fullmatch(key) else None
    if not folder or not os.path.exists(os.path.join(folder, "manifest.json")): return jsonify(error="build it first"), 404
    man = json.load(open(os.path.join(folder, "manifest.json")))
    if man.get("joint") != "isopod" or key.endswith("-preview") or not man.get("kinematics", {}).get("pivots"): return jsonify(error="a coupon is cut from a finished isopod-model build"), 400
    flat = os.path.join(folder, "coupon.stl")
    if not os.path.exists(flat):
        import trimesh, coupon as CP
        try:                                                               # 8 Dec 2026: cut the coupon from the CLEARED pieces (same open_tight cut as the print), not the raw build
            pieces, _, _ = _cleared_pieces(folder, man)
        except Exception as ex:
            return jsonify(error=f"the joint-clearance cut failed, so a coupon would not match the print: {str(ex)[:160]}"), 500
        try: cut = CP.coupon(pieces[:3], man["kinematics"]["pivots"], float(man["kinematics"].get("kit", 1.0)))
        except ValueError as ex: return jsonify(error=str(ex)), 400
        tmp = flat + ".part"; trimesh.util.concatenate(cut).export(tmp, file_type="stl"); os.replace(tmp, flat)
    return _send_stl(flat, f"trilobite_{key[:10]}_coupon.stl")


_CACHE_KEY = re.compile(r"[0-9a-f]{10}(-[A-Za-z0-9.]+)*")
@app.get("/files/<key>/<path:name>")
def files(key, name):
    if not _CACHE_KEY.fullmatch(key) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name): return jsonify(error="no such file"), 404
    return send_from_directory(os.path.join(CACHE, key), name)

def _evict(max_dirs=60):
    dirs = sorted(glob.glob(os.path.join(CACHE, "*")), key=os.path.getmtime)
    for d in dirs[:-max_dirs]: shutil.rmtree(d, ignore_errors=True)

import grow as GROW                                                                      # /grow: the build as ontogeny (10 Dec 2026)
app.register_blueprint(GROW.make_blueprint(app, ROOT, PROGRESS, CACHE, on_poll=_note_poll))
import agent as AGENT
app.register_blueprint(AGENT.make_blueprint(app, schema, I, _presets, _measure, LOCK))   # /llms.txt and /api/agent/*: the way in for programs

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, threaded=True)
