"""11 Dec 2026: the pin joint's bevel band fits the animal (assemble._fit_band).

A band of the rule's width strands a tip swept back behind the cut, or a spine rooted on the corner the band removes,
as a body of its own, and the part cannot be measured. The band of the joint that does it is then narrowed to the widest
that leaves the part whole (the last segment's rear, whose band is meant to span the plate, is first tried at the
plate's real width). A part that is whole under the rule is not touched. Three animals from a 200-animal sample about
the order presets (scripts/library.sample_presets, seed 1) that failed on main at 0693382; one part each."""
import os, sys
import numpy as np, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
os.environ.setdefault("TRILO_RECORD", "0")
import schema, sweep, assemble, instrument as I, mesh as M
from joints import pin as PIN

CASES = [   # preset, what the sample changed, the part that came apart, how its band is fitted
    ("phacopida", dict(relief=17.2429, segCount=9, cephFrac=0.2869, pygFrac=0.1943, overlap=0.7329, widthThoraxRear=0.3797, pygMarginalLen=0.4143), "seg1", "narrower"),
    ("odontopleurida", dict(relief=19.3963, segCount=10, cephFrac=0.4146, pygFrac=0.1813, overlap=0.2071, widthThoraxRear=0.6665, genalSpine=0.3607, spineBase=0.3607,
                            pygSpine=0.4509, axialSpine=0.1803, pygMarginalLen=0.4058), "seg9", "wider"),
    ("harpetida", dict(relief=22.7536, segCount=10, cephFrac=0.3116, pygFrac=0.0704, overlap=0.5278, widthThoraxRear=0.5851, genalSpine=0.7043, pygMarginalLen=0.2934), "head", "narrower"),
]


def _P(preset, change):
    cwd = os.getcwd(); os.chdir(ROOT)
    try: base = schema.coerce(sweep.load_presets()[preset], base=schema.table_defaults(), quiet=True)
    finally: os.chdir(cwd)
    return I._measured(schema.coerce(dict(base, **change), base=base, quiet=True))


def _part(P, name, fit):
    keep = assemble.FIT_BAND; assemble.FIT_BAND = fit; notes = []
    try: m = assemble.part(P, name, PIN, bevel_deg=I.BOUND_DEG, grid=I.MEASURE_GRID, notes=notes)
    finally: assemble.FIT_BAND = keep
    return m, [n for n in notes if n[1] == "band fitted"]


@pytest.mark.parametrize("preset,change,name,how", CASES, ids=[c[0] for c in CASES])
def test_a_part_the_rule_strands_is_made_whole(preset, change, name, how):
    P = _P(preset, change)
    before, _ = _part(P, name, False); assert len(M.bodies(before)) > 1                    # as built before: a tip or a spine on its own
    after, fitted = _part(P, name, True)
    assert len(M.bodies(after)) == 1 and after.is_watertight and len(fitted) == 1
    a, b = (float(v) for v in fitted[0][2].split(" mm")[0].split(" ")[1::2])               # "rear 69.3 -> 61.7 mm"
    assert (b < a) if how == "narrower" else (b > a)
    assert b >= PIN.band_range(P, assemble._module_and_plan(P, name, [])[2]["rear"])[0] - 1e-6   # never below the hinge's own width


def test_a_part_that_is_whole_under_the_rule_is_not_touched():
    P = _P("proetida", {})
    for name in ("head", "seg0", "seg3", "tail"):
        off, _ = _part(P, name, False); on, fitted = _part(P, name, True)
        assert fitted == [] and len(M.bodies(on)) == 1
        assert abs(float(on.volume) - float(off.volume)) <= 1e-6 * abs(float(off.volume)) and np.abs(on.bounds - off.bounds).max() < 1e-6
