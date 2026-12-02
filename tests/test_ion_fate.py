"""tests/test_ion_fate.py — ion_fate_log: per-impact fate and exit velocity of the incident ion.

Checked in LAMMPS 2022 (ReaxFF, 4x4 C(100) 2x1, O+ 100 eV): at 80 deg the ions reflected
alone (fate 1, with their exit velocity), at 0 deg they were retained (fate 0, position).
"""
from pathlib import Path

import pytest

from diamond_etch_md import SimSpec, compute_ml, make_sim, validate
from diamond_etch_md.lammps.head import get_head_lmp
from diamond_etch_md.spec import CyclePhase


def _spec(**kw):
    base = dict(orientation="100", surface="2x1", species="O", energy=100.0, ion_angle=70.0,
                box_x=8, box_y=8, box_depth=4, ml=compute_ml("100", 8, 8), name="t")
    base.update(kw)
    return SimSpec(**base)


def test_ion_tagged_after_insertion_and_logged_after_thermalize():
    head = get_head_lmp(_spec(ion_fate_log=True))
    loop = head[head.index("label\t\tloop"):]
    i_run1 = loop.index("run 1 post no")
    i_tag = loop.index("group       iontrk union insert insert")
    i_therm = loop.index("include thermalize.lmp")
    i_end = loop.index("append ion_fate.txt")
    i_clear = loop.index("group       iontrk clear")
    assert i_run1 < i_tag < i_therm < i_end < i_clear
    pre = head[:head.index("label\t\tloop")]
    assert "variable    ion_fate index 1" in pre and "group       iontrk empty" in pre


def test_off_by_default():
    head = get_head_lmp(_spec())
    assert "iontrk" not in head and "ion_fate" not in head


def test_sweep_hook_is_inert_unless_enabled():
    sweep = (Path(__file__).parents[1] / "diamond_etch_md/lammps/templates/sweep.lmp").read_text()
    assert "variable    ion_fate index 0" in sweep
    assert sweep.index("include ion_fate_sweep.lmp") < sweep.index("delete_atoms group small_clust")


def test_builder_copies_template(tmp_path):
    make_sim(_spec(ion_fate_log=True), tmp_path / "a")
    assert (tmp_path / "a" / "ion_fate_sweep.lmp").exists()
    make_sim(_spec(name="t2"), tmp_path / "b")
    assert not (tmp_path / "b" / "ion_fate_sweep.lmp").exists()


@pytest.mark.parametrize("kw", [
    dict(flux_ratio=2),
    dict(single_impact=True),
    dict(phases=[CyclePhase(species="Ar", energy=50, fluence_ml=1),
                 CyclePhase(species="O", energy=15, fluence_ml=1)]),
])
def test_unsupported_modes_rejected(kw):
    with pytest.raises(SystemExit):
        validate(_spec(ion_fate_log=True, **kw))


def test_ion_only_accepted():
    validate(_spec(ion_fate_log=True, ion_azimuth_random=True))
