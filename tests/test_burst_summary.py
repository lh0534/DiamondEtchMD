"""Summary statistics of radical-burst runs: per-radical yield and per-atom sticking."""
from diamond_etch_md import SimSpec
from diamond_etch_md.analysis.summary import analyze_run, write_summary


def _spec():
    return SimSpec(species="Ar", energy=100.0, flux_ratio=4, radical_burst=True,
                   radical_energy=0.2, ml=36)


def _write(d, products, radical_log=True):
    # ion c, then the burst before ion c+1 (logged as (c, 1)); 4 O per burst
    (d / "ncarbon.txt").write_text(
        "0 0 700 0 0\n"
        "1 0 700 0 0\n"
        "1 1 698 0 1\n"     # burst 1: 2 C removed, net +1 O
        "2 0 697 0 1\n"
        "2 1 697 0 4\n"     # burst 2: no C removed, net +3 O
        "3 0 697 0 4\n")
    (d / "etch_products.txt").write_text(products)
    if radical_log:
        (d / "radical_log.txt").write_text(
            "".join(f"{c} {i} 0.2 0 90 1\n" for c in (1, 2) for i in range(1, 5)))


TAGGED = ("1 1 1 0 1 0 0.01 0\n"     # CO during burst 1
          "1 1 1 0 0 0 0.01 0\n"     # C during burst 1
          "1 1 0 0 1 0 0.01 1\n"     # O reflected (burst-end cleanup)
          "2 1 0 0 1 0 0.01 0\n"     # O reflected during burst 2
          "2 0 1 0 0 0 0.02 0\n")    # C from ion 2


def test_burst_per_radical_yield_and_sticking(tmp_path):
    _write(tmp_path, TAGGED)
    st = analyze_run(tmp_path, spec=_spec())
    assert st["is_burst"] and st["n_bursts"] == 2
    assert st["n_radical_impacts"] == 8                   # atoms, not burst rows
    assert abs(st["etch_yield_per_radical"] - 2 / 8) < 1e-12
    assert st["n_radical_bounce"] == 2                    # reflected O atoms
    assert abs(st["radical_sticking"] - (1 - 2 / 8)) < 1e-12
    write_summary(st, tmp_path / "summary.txt")
    text = (tmp_path / "summary.txt").read_text()
    assert "8 O atoms in 2 bursts" in text
    assert "2 reflected O atoms / 8 radicals" in text


def test_burst_size_from_spec_without_radical_log(tmp_path):
    _write(tmp_path, TAGGED, radical_log=False)
    st = analyze_run(tmp_path, spec=_spec())
    assert st["n_radical_impacts"] == 8
    assert abs(st["etch_yield_per_radical"] - 0.25) < 1e-12


def test_untagged_burst_products_give_no_sticking(tmp_path):
    # runs built before burst products were tagged cn = 1
    _write(tmp_path, "1 0 0 0 1 0 0.01\n2 0 1 0 0 0 0.02\n")
    st = analyze_run(tmp_path, spec=_spec())
    assert st["radical_sticking"] is None and st["burst_products_untagged"]
