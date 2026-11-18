"""tests/test_ion_azimuth.py — ion_azimuth_random: a new ion azimuth every impact."""
import pytest

from diamond_etch_md import SimSpec, compute_ml, validate
from diamond_etch_md.lammps.head import get_head_lmp
from diamond_etch_md.spec import CyclePhase


def _spec(**kw):
    base = dict(orientation="100", surface="2x1", species="Ar", energy=115.0, ion_angle=65.0,
                box_x=8, box_y=8, box_depth=4, ml=compute_ml("100", 8, 8))
    base.update(kw)
    return SimSpec(**base)


def test_random_azimuth_redraws_velocity_each_impact():
    head = get_head_lmp(_spec(ion_azimuth_random=True))
    loop = head[head.index("label\t\tloop"):]
    i_c, i_az = loop.index("variable    c equal ${c}+1"), loop.index("variable    ion_azimuth equal $(random(0.0,360.0,")
    i_vx = loop.index("velx equal sin(${ion_angl}*PI/180)*cos(${ion_azimuth}*PI/180)")
    i_dep = loop.index("fix     depo insert deposit")
    assert i_c < i_az < i_vx < i_dep                     # drawn after c increments, before the deposit
    assert "v_seed_adjust" in loop[i_az:i_vx]            # no ${...} inside $(...): LAMMPS rejects it
    assert 'append ion_azimuth.txt' in loop


def test_fixed_azimuth_by_default():
    head = get_head_lmp(_spec())
    assert "ion_azimuth equal $(random" not in head and "ion_azimuth.txt" not in head


def test_rie_runs_supported():
    validate(_spec(ion_azimuth_random=True, flux_ratio=2))


@pytest.mark.parametrize("kw", [
    dict(phases=[CyclePhase(species="Ar", energy=50, fluence_ml=1),
                 CyclePhase(species="O", energy=15, fluence_ml=1)]),
    dict(single_impact=True),
])
def test_unsupported_modes_rejected(kw):
    with pytest.raises(SystemExit):
        validate(_spec(ion_azimuth_random=True, **kw))
