"""
scripts/buildable.py: the buildable region of the body-plan triangle (10 Dec 2026), for the prism page.

The 22 Nov 2026 figure (paper Fig. 3 a-b), redone as a repo script: one order preset, the pin (instrument) model, a grid
of body plans over the head / thorax / tail triangle at a few segment counts ("plates"), each plan built once at the
preset's length and, if a part fails, again with a longer body. The schema is unclamped since 24 Nov (fd5c243): head and
tail fractions and segment counts may leave the fossils' sampled box, so the triangle can be measured instead of assumed.

    python scripts/buildable.py                                 # proetida, plates 3 / 10 / 20 segments, one process
    python scripts/buildable.py --shard 0/4 & ... --shard 3/4   # the same grid split over four processes (each writes
                                                                #   web/static/prism/buildable.part0.json ...)
    python scripts/buildable.py --merge                         # join the parts -> web/static/prism/buildable.json

What it writes (web/static/prism/buildable.json):
    preset, schema, box (the old sampled ranges, drawn as the diamond), domain (what coerce clamps to now),
    plates: [{n, step, plans: [{c, p, status, dist, length, unsane, s}]}]
      status: sound    built as one sane body per part at the preset's length
              longer   failed at the preset's length, sound with a longer body (length x2 or x4; `length` says which)
              fail     a part fails at every length tried (`unsane` names it)
              notail   pygFrac 0: no tail to build (the head-thorax edge of the triangle)
      dist:   distance in (c, p) to the nearest plan on the same plate that is fail or notail, capped at DIST_CAP; the
              colour of the plate. (A plan that needs a longer body counts as buildable.)
    column: one body plan (the preset's own c, p) built at a run of segment counts with the body growing to keep the
            segment pitch, so the prism's height axis is measured too: [{n, status, length, unsane, s}]

Status is instrument.build_animal's own verdict (unsane_parts), the same check the sweep and the measurements use.
Exploratory: this is the print-free pin model and one preset; nothing here touches instrument 2.1 or its references.
"""
import os, sys, json, time, glob, argparse, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT_DIR = os.path.join(ROOT, "web", "static", "prism")
PLATES = ((3, 0.10), (10, 0.05), (20, 0.10))         # (segments, grid step in c and p): 55 / 210 / 55 plans
LONGER = (2.0, 4.0)                                   # a failed plan is retried with the body this many times longer
COLUMN_N = (1, 2, 3, 4, 6, 8, 12, 16, 20, 25, 30, 40, 50, 60)
DIST_CAP = 0.4
KEYS = ("cephFrac", "pygFrac", "segCount", "widthThoraxRear")


def base_params(preset):
    import schema
    f = os.path.join(ROOT, "presets", preset + ".json")
    raw = json.load(open(f))["params"] if os.path.exists(f) else schema.PRESETS[preset]
    return schema.coerce(raw, base=schema.table_defaults(), quiet=True)


def grid(step):
    """(c, p) on a step grid inside the triangle: c, p >= 0 and c + p < 1 (the thorax keeps some length)."""
    k = int(round(1.0 / step)); out = []
    for i in range(k):
        for j in range(k - i):
            out.append((round(i * step, 4), round(j * step, 4)))
    return out


def plans(preset):
    base = base_params(preset); jobs = []
    for n, step in PLATES:
        for c, p in grid(step): jobs.append(dict(kind="plate", n=n, step=step, c=c, p=p))
    for n in COLUMN_N: jobs.append(dict(kind="column", n=n, c=float(base["cephFrac"]), p=float(base["pygFrac"])))
    return base, jobs


def build_once(base, c, p, n, length):
    import schema, instrument as I
    P, _ = schema.coerce_report(dict(base, cephFrac=c, pygFrac=p, segCount=n, length=length), base=base)
    t = time.time()
    try: r = I.build_animal(P); unsane = list(r["unsane_parts"])
    except Exception as ex: unsane = ["build: " + str(ex)[:60]]
    return unsane, round(time.time() - t, 1), float(P["length"])


def run_job(base, job):
    c, p, n = job["c"], job["p"], job["n"]
    if job["kind"] == "column":                                  # the body grows with the count so the segment pitch holds
        th0 = (1.0 - float(base["cephFrac"]) - float(base["pygFrac"])) * float(base["length"]) / float(base["segCount"])
        lengths = [max(float(base["length"]), th0 * n / max(1e-6, 1.0 - c - p))]
    else:
        lengths = [float(base["length"])] + [float(base["length"]) * m for m in LONGER]
    if p <= 1e-9 and job["kind"] == "plate":                     # no tail: the head-thorax edge; built once to record it
        unsane, s, L = build_once(base, c, p, n, lengths[0])
        return dict(job, status="notail" if unsane else "sound", dist=0.0, length=L, unsane=unsane, s=s)
    tried = []
    for k, L in enumerate(lengths):
        unsane, s, L = build_once(base, c, p, n, L); tried.append((unsane, s, L))
        if not unsane:
            return dict(job, status="sound" if k == 0 else "longer", length=L, unsane=[], s=round(sum(t[1] for t in tried), 1))
    return dict(job, status="fail", length=tried[0][2], unsane=tried[0][0], s=round(sum(t[1] for t in tried), 1))


def distances(plate):
    bad = [(q["c"], q["p"]) for q in plate if q["status"] in ("fail", "notail")]
    for q in plate:
        if q["status"] in ("fail", "notail"): q["dist"] = 0.0; continue
        d = min((math.hypot(q["c"] - c, q["p"] - p) for c, p in bad), default=DIST_CAP)
        q["dist"] = round(min(DIST_CAP, d), 4)


def merge(preset, out):
    import schema
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "buildable.part*.json"))): rows += json.load(open(f))["rows"]
    plates = []
    for n, step in PLATES:
        pl = [dict(c=r["c"], p=r["p"], status=r["status"], length=r["length"], unsane=r["unsane"], s=r["s"])
              for r in rows if r["kind"] == "plate" and r["n"] == n]
        distances(pl); plates.append(dict(n=n, step=step, plans=sorted(pl, key=lambda q: (q["c"], q["p"]))))
    col = sorted([dict(n=r["n"], status=r["status"], length=r["length"], unsane=r["unsane"], s=r["s"]) for r in rows if r["kind"] == "column"], key=lambda q: q["n"])
    PM = {q.key: q for q in schema.PARAMS}
    box = {k: [PM[k].lo, PM[k].hi] for k in KEYS}
    dom = {k: list(PM[k].domain()) if hasattr(PM[k], "domain") else [PM[k].dlo if PM[k].free else PM[k].lo, PM[k].dhi if PM[k].free else PM[k].hi] for k in KEYS}
    base = base_params(preset)
    data = dict(preset=preset, schema=schema.SCHEMA_VERSION, model="pin", made=time.strftime("%Y-%m-%d"),
                base=dict(c=float(base["cephFrac"]), p=float(base["pygFrac"]), n=int(base["segCount"]), length=float(base["length"])),
                box=box, domain=dom, dist_cap=DIST_CAP, plates=plates, column=col,
                note="pin model, one preset: exploratory, not part of the pre-registered measurements")
    json.dump(data, open(out, "w"), separators=(",", ":"))
    n_all = sum(len(p["plans"]) for p in plates)
    for p in plates:
        st = [q["status"] for q in p["plans"]]
        print(f"plate {p['n']:2d}: {len(st)} plans, sound {st.count('sound')}, longer {st.count('longer')}, fail {st.count('fail')}, notail {st.count('notail')}")
    print(f"column: {[(q['n'], q['status']) for q in col]}")
    print(f"{n_all} plans -> {out} ({os.path.getsize(out) // 1024} KB)")


def main():
    A = argparse.ArgumentParser(); A.add_argument("--preset", default="proetida"); A.add_argument("--shard", default="0/1")
    A.add_argument("--merge", action="store_true"); A.add_argument("--out", default=os.path.join(OUT_DIR, "buildable.json"))
    a = A.parse_args()
    if a.merge: return merge(a.preset, a.out)
    i, n = (int(x) for x in a.shard.split("/"))
    base, jobs = plans(a.preset); mine = [j for k, j in enumerate(jobs) if k % n == i]
    part = os.path.join(OUT_DIR, f"buildable.part{i}.json"); rows = []
    if os.path.exists(part):                                                 # resume: keep what an earlier run finished
        rows = json.load(open(part))["rows"]; done = {(r["kind"], r["n"], r["c"], r["p"]) for r in rows}
        mine = [j for j in mine if (j["kind"], j["n"], j["c"], j["p"]) not in done]
    t0 = time.time()
    for k, job in enumerate(mine):
        r = run_job(base, job); rows.append(r)
        print(f"[{i}/{n}] {k + 1}/{len(mine)} {job['kind']} n={job['n']} c={job['c']:.2f} p={job['p']:.2f} -> {r['status']} ({r['s']} s; {round(time.time() - t0)} s so far)", flush=True)
        json.dump(dict(preset=a.preset, rows=rows), open(part, "w"))
    if n == 1: merge(a.preset, a.out)


if __name__ == "__main__":
    main()
