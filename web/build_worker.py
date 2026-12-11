"""A single isopod-model build, run as its own process (10 Dec 2026).

    python web/build_worker.py <jobfile.json>

jobfile: {"P":..., "head":..., "body":..., "folder":..., "key":..., "preview":bool, "n_parts":int, "notes":[...]}

Running each build in its own process is what lets the server build several animals at once (the build code keeps
state in module globals -- PROGRESS_HOOK, ROWS_INFO, PREVIEW, ... -- so two builds in one process would corrupt each
other) and cancel a build cleanly (kill the process). The worker writes progress to <folder>/progress.json and the
page's live events to <folder>/live.jsonl as it goes; it writes manifest.json ONLY on success (save-on-finish), so a
killed/abandoned build leaves nothing to serve. Exit 0 = built, 2 = build error, other = crashed/killed."""
import os, sys, json, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "isopod_model")); sys.path.insert(0, os.path.join(HERE, ".."))


def _atomic_json(path, obj):
    tmp = path + ".part"; json.dump(obj, open(tmp, "w"), default=str); os.replace(tmp, path)


def main(jobfile):
    job = json.load(open(jobfile, encoding="utf-8"))
    P, head, bspec = job["P"], job.get("head"), job.get("body")
    folder, key, preview = job["folder"], job["key"], bool(job.get("preview"))
    os.makedirs(folder, exist_ok=True)
    live_path = os.path.join(folder, "live.jsonl")
    open(live_path, "w").close()                                   # fresh event log for this build
    seq = [0]
    def emit(ev, **kw):
        rec = dict(seq=seq[0], ev=ev, t=round(time.time() - t0, 2), **kw); seq[0] += 1
        with open(live_path, "a", encoding="utf-8") as f: f.write(json.dumps(rec, default=str) + "\n")

    import app, schema                                             # reuse the server's build core + manifest shape
    import grow as GROW
    IB = app._isopod_body()
    t0 = time.time()
    IB.PROGRESS_HOOK = lambda done, total: _atomic_json(os.path.join(folder, "progress.json"), dict(done=done, total=total))
    IB.SNAPSHOT_HOOK = _file_hook(emit, folder, key) if job.get("live") else None    # the grow page's ontogeny events -> the jsonl

    emit("building")
    try:
        out, kin, checks = app._build_isopod(P, folder, head, bspec, preview=preview)
    except Exception as ex:
        IB.SNAPSHOT_HOOK = None
        _atomic_json(os.path.join(folder, "error.json"), dict(error=f"build failed: {str(ex)[:160]}"))
        emit("error", error=str(ex)[:160]); sys.exit(2)
    IB.SNAPSHOT_HOOK = None
    man = dict(key=key, parts=out, kinematics=kin, print=checks, schema_notes=job.get("notes", []),
               build_notes=[], build_seconds=round(time.time() - t0, 1), schema=schema.SCHEMA_VERSION, joint="isopod",
               fill_mm=0, head=head or "crescent", body=bspec)
    _atomic_json(os.path.join(folder, "params.json"), P)
    _atomic_json(os.path.join(folder, "manifest.json"), man)       # save-on-finish: the manifest appears only now, atomically
    if kin.get("stops_from") == "cached build": emit("cached")       # 11 Dec 2026: only the curl stops were cut, on pieces built before: nothing was drawn live, so the page replays the finished animal
    else: emit("done", parts=out, kinematics=kin, build_seconds=man["build_seconds"])
    sys.exit(0)


def _file_hook(emit, folder, key):
    """A body.SNAPSHOT_HOOK like grow.hook, but it logs to this build's jsonl (events the parent relays) instead of an
    in-process registry. Snapshots land as live_<nn>_<part>.stl in the folder, served by /files like the rest."""
    import grow as GROW
    import numpy as np, queue, threading, json as _json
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
                f, sk = GROW.sketch(m, cover); st["feet"].append(f); st["sk"][name] = sk
                emit("sketch", k=k, name=name, n=n, **sk)
                if len(st["sk"]) == n:
                    try: _json.dump(st["sk"], open(os.path.join(folder, "sketch.json"), "w"))
                    except Exception: pass
            except Exception as ex: print("[worker sketch]", name, str(ex)[:120], flush=True)
    threading.Thread(target=sketcher, daemon=True).start()
    def h(ev, k, n, info):
        if ev in ("head", "drawn"):
            m = info().copy(); m.apply_scale(1.0 / st["s"]); jobs.put((k, n, GROW.part_name(k, n), m))
            if ev == "drawn":
                if k == n - 1: jobs.put(None)
                return
        if ev == "plan":
            st["s"] = float(info["s"])
            emit("plan", n=n, names=[GROW.part_name(i, n) for i in range(n)], offsets=[round(o / st["s"], 3) for o in info["offsets"]])
        elif ev in ("head", "cut"):
            m = info().copy(); m.apply_scale(1.0 / st["s"]); name = GROW.part_name(k, n); fn = f"live_{k:02d}_{name}.stl"
            tmp = os.path.join(folder, fn + ".part"); m.export(tmp, file_type="stl"); os.replace(tmp, os.path.join(folder, fn))
            emit(ev, k=k, name=name, n=n, stl=f"/files/{key}/{fn}")
        elif ev == "joint":
            emit("joint", k=k, name=GROW.part_name(k, n), n=n)
    return h


if __name__ == "__main__":
    main(sys.argv[1])
