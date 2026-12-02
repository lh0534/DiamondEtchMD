"""
cli.py — command-line interface for DiamondEtchMD.

Generates a simulation directory (config.lmp, head.lmp, make_surf.lmp, submit,
and symlinks to shared scripts) from surface and bombardment parameters.

Usage:
    diamond-etch-md [options] <outdir>

Examples:
    diamond-etch-md --orientation 100 --surface 1x1 --energy 0.5 my_sim
    diamond-etch-md --orientation 100 --surface 2x1_O --energy 0.5 my_sim
    diamond-etch-md --orientation 100 --surface O_ether --energy 0.5 my_sim
    diamond-etch-md --orientation 111 --surface 2x1_pandey --energy 1.0 my_sim
    diamond-etch-md --orientation 111 --surface 2x1_pandey_O --energy 1.0 my_sim
    diamond-etch-md --species Ar --energy 100 --box-depth 10 my_sim
    diamond-etch-md --species O2 --energy 50 my_sim
"""

import argparse
from pathlib import Path

from .orientations import ORIENT
from .species import SPECIES
from .spec import SimSpec, compute_ml, validate
from .builder import make_sim, make_ale

# Default surface per orientation (used when --surface is omitted)
_DEFAULT_SURFACE = {
    "100": "1x1",
    "110": "",
    "111": "1x1",
    "113": "",
    "hex0001": "1x1",
    "hex1120": "1x1",
    "hex1010": "1x1",
    "119": "2x1_DB",
    "557": "1x1",
    "775": "1x1",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("outdir", help="Output directory for the simulation")

    surf = p.add_argument_group("surface")
    surf.add_argument(
        "--orientation", default="100", choices=list(ORIENT),
        help="Crystal surface orientation (default: 100)",
    )
    surf.add_argument(
        "--surface", default=None,
        help=(
            "Surface state (reconstruction + termination). Default: 1x1 for 100/111.\n"
            "  100: 1x1, 2x1, 2x1_O, O_ether\n"
            "  110: O  (or omit for unterminated)\n"
            "  111: 1x1, 2x1_single, 2x1_pandey, 1x1_O, 2x1_single_O, 2x1_pandey_O\n"
            "  113: O  (or omit for unterminated)"
        ),
    )
    surf.add_argument(
        "--temperature", type=float, default=300.0, metavar="K",
        help="Substrate temperature in K (default: 300)",
        dest="surface_temperature",
    )

    bomb = p.add_argument_group("bombardment")
    bomb.add_argument(
        "--species", default="O", choices=list(SPECIES),
        help="Incident species (default: O)",
    )
    bomb.add_argument(
        "--energy", type=float, default=0.5, metavar="eV",
        help="Incident particle energy in eV (default: 0.5)",
    )
    bomb.add_argument(
        "--angle", type=float, default=0.0, metavar="deg", dest="ion_angle",
        help="Ion incidence angle in degrees from surface normal (default: 0)",
    )
    bomb.add_argument(
        "--flux-ratio", type=int, default=0, dest="flux_ratio", metavar="N",
        help=(
            "RIE-etch: number of O• radicals deposited before each ion impact "
            "(0 = ion-etch, no radicals; default: 0)"
        ),
    )
    bomb.add_argument(
        "--radical-energy", type=float, default=0.2, dest="radical_energy", metavar="eV",
        help="Kinetic energy per O• radical for RIE-etch (default: 0.2 eV)",
    )
    bomb.add_argument(
        "--radical-temperature", type=float, default=None, dest="radical_temperature",
        metavar="K",
        help=(
            "Enable Maxwell-Boltzmann radical speed sampling at this temperature "
            "(overrides --radical-energy; default: None = fixed energy)"
        ),
    )
    bomb.add_argument(
        "--radical-angle", type=float, default=0.0, dest="radical_angle", metavar="deg",
        help="Radical incidence angle from surface normal in fixed-angle mode (default: 0)",
    )
    bomb.add_argument(
        "--radical-angle-distribution", action="store_true", dest="radical_angle_distribution",
        help="Enable Lambert cosine angle distribution for O• radicals",
    )
    bomb.add_argument(
        "--radical-energy-dist", choices=["flux", "gas"], default="flux",
        dest="radical_energy_dist",
        help=(
            "Boltzmann radical energy distribution: flux = E*exp(-E/kT), the flux "
            "striking a surface (default); gas = sqrt(E)*exp(-E/kT)"
        ),
    )
    bomb.add_argument(
        "--radical-energy-threshold", type=float, nargs="?", const=0.1, default=None,
        dest="radical_energy_threshold", metavar="eV",
        help=(
            "Skip (no MD; counted as reflected) Boltzmann radical draws below this "
            "energy; bare flag = 0.1 eV (requires --radical-temperature)"
        ),
    )
    bomb.add_argument(
        "--radical-threshold-on", choices=["total", "normal"], default="total",
        dest="radical_threshold_on",
        help="Compare the threshold to the total energy (default) or the normal component E*cos^2(theta)",
    )
    bomb.add_argument(
        "--dump-mode", default="all", dest="dump_mode",
        choices=["all", "etch_only", "none"],
        help=(
            "Trajectory dump mode: all = every impact, "
            "etch_only = only impacts with C-containing etch or channeling, "
            "none = no dumps (default: all)"
        ),
    )

    sim = p.add_argument_group("simulation size")
    sim.add_argument(
        "--fluence", type=int, default=50, metavar="ML",
        help="Total fluence in monolayers (default: 50)",
    )
    sim.add_argument(
        "--ml", type=int, default=0,
        help="Atoms per monolayer (default: auto-computed: 100→81, 111→90, 113→108)",
    )
    sim.add_argument(
        "--box-x", type=int, default=0, dest="box_x", metavar="N",
        help="Lateral box size in x lattice units (default: orientation-specific)",
    )
    sim.add_argument(
        "--box-y", type=int, default=0, dest="box_y", metavar="N",
        help="Lateral box size in y lattice units (default: orientation-specific)",
    )
    sim.add_argument(
        "--box-depth", type=int, default=0, dest="box_depth", metavar="N",
        help="Surface depth lat_top in lattice units (default: 3)",
    )
    sim.add_argument(
        "--impact-time", type=float, default=1000.0, dest="impact_time", metavar="fs",
        help="Simulation time per ion impact in fs (default: 1000)",
    )
    sim.add_argument(
        "--thermalization-time", type=float, default=500.0,
        dest="thermalization_time", metavar="fs",
        help="Thermalization time after each impact in fs (default: 500)",
    )

    job = p.add_argument_group("SLURM")
    job.add_argument(
        "--wall-hours", type=int, default=24, dest="wall_hours",
        help="Job wall-clock time limit in hours (default: 24)",
    )
    job.add_argument(
        "--name", default="",
        help="SLURM job name (default: auto-generated from orientation/species/energy/T)",
    )
    job.add_argument(
        "--account", default="dgraves",
        help="SLURM account to charge (default: dgraves)",
    )
    job.add_argument(
        "--email", default="",
        help="Email address for SLURM END/FAIL notifications (default: none)",
    )
    job.add_argument(
        "--lammps-module", default="lammps/kokkos/gpu_della9_2022",
        dest="lammps_module",
        help="LAMMPS module to load in submit script (default: lammps/kokkos/gpu_della9_2022)",
    )
    job.add_argument(
        "--plot-interval-hours", type=int, default=12, dest="plot_interval_hours",
        metavar="H",
        help="Hours between auto-plot runs during the job (0 = disabled, default: 12)",
    )
    job.add_argument(
        "--nice", type=int, default=2,
        help="SLURM --nice priority offset (must be >= 1, default: 2)",
    )

    return p


def main():
    args = build_parser().parse_args()

    orient_cfg = ORIENT[args.orientation]
    dx, dy, dz = orient_cfg["default_box"]

    box_x = args.box_x or dx
    box_y = args.box_y or dy

    surface = args.surface if args.surface is not None else _DEFAULT_SURFACE[args.orientation]

    computed_ml = compute_ml(args.orientation, box_x, box_y)
    ml = args.ml if args.ml else computed_ml

    spec = SimSpec(
        orientation          = args.orientation,
        surface              = surface,
        surface_temperature  = args.surface_temperature,
        species              = args.species,
        energy               = args.energy,
        ion_angle            = args.ion_angle,
        fluence              = args.fluence,
        ml                   = ml,
        box_x                = box_x,
        box_y                = box_y,
        box_depth            = args.box_depth or dz,
        impact_time          = args.impact_time,
        thermalization_time  = args.thermalization_time,
        wall_hours           = args.wall_hours,
        account              = args.account,
        email                = args.email,
        lammps_module        = args.lammps_module,
        plot_interval_hours  = args.plot_interval_hours,
        nice                 = args.nice,
        flux_ratio           = args.flux_ratio,
        radical_energy       = args.radical_energy,
        radical_temperature  = args.radical_temperature,
        radical_angle        = args.radical_angle,
        radical_angle_distribution   = args.radical_angle_distribution,
        radical_energy_dist  = args.radical_energy_dist,
        radical_energy_threshold = args.radical_energy_threshold,
        radical_threshold_on = args.radical_threshold_on,
        dump_mode            = args.dump_mode,
        name                 = args.name or (
            f"{args.orientation}_{args.species}_{args.energy}eV"
            f"_{int(args.surface_temperature)}K"
        ),
    )

    validate(spec)
    make_sim(spec, Path(args.outdir))


def plot_main():
    """Entry point for diamond-etch-md-plot.

    Usage:
        diamond-etch-md-plot <sim_dir> [options]

    Generates analysis plots and summary.txt in the simulation directory.
    Reads spec.json (written by make_sim) to recover SimSpec automatically.
    """
    import argparse
    from .analysis.cna import load_cna_series, update_cna_cache, save_cna_cache, _CACHE_NAME
    from .analysis.plot import make_plots
    from .analysis.summary import analyze_run, write_summary

    pp = argparse.ArgumentParser(
        description="Generate analysis plots and summary.txt for a DiamondEtchMD simulation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pp.add_argument("sim_dir", help="Simulation directory (must contain ncarbon.txt)")
    pp.add_argument(
        "--ml", type=int, default=0,
        help="Atoms per monolayer (auto-loaded from spec.json if 0)",
    )
    pp.add_argument(
        "--no-cna", action="store_true",
        help="Skip CNA analysis (faster; omits amorphous C plots and stats)",
    )
    pp.add_argument(
        "--cna", action="store_true",
        help="Plot using existing cna_cache.json without running any new CNA computation",
    )
    pp.add_argument(
        "--cna-run", action="store_true", dest="cna_run",
        help="Update CNA cache (compute new impacts) using cna_stride from spec.json, then plot",
    )
    pp.add_argument(
        "--cna-stride", type=int, default=1, dest="cna_stride", metavar="N",
        help="Analyze every N-th impact_snaps/*.data for CNA (default: 1 = every impact)",
    )
    pp.add_argument(
        "--n-blocks", type=int, default=10, dest="n_blocks",
        help="Number of blocks for block-averaging uncertainties (default: 10)",
    )
    pp.add_argument(
        "--render", "--render-phases", action="store_true", dest="render",
        help="OVITO-render snapshots: render_density_vs_fluence.gif/.mp4 for any "
             "sim; cycling also gets phase_ends_render_density.png (needs xvfb + OVITO)",
    )
    pp.add_argument(
        "--two-sides", action="store_true", dest="two_sides",
        help="With --render: add a second render of each snapshot viewed from 90° "
             "next to the 0° view",
    )
    pp.add_argument(
        "--fixed-z", action="store_true", dest="fixed_z",
        help="With --render: place the camera once, from the initial slab (impact_snaps/0.data), "
             "instead of re-centring every frame on its own lattice bottom, so the surface "
             "visibly recedes; heights are then measured from the initial lattice bottom",
    )
    args = pp.parse_args()
    if args.two_sides and not args.render:
        print("Note: --two-sides only affects --render; ignoring.")
    if args.fixed_z and not args.render:
        print("Note: --fixed-z only affects --render; ignoring.")
    views = (0, 90) if args.two_sides else (0,)

    sim_dir = Path(args.sim_dir)
    spec = None
    spec_path = sim_dir / 'spec.json'
    if spec_path.exists():
        from .analysis.plot import _load_spec
        spec = _load_spec(spec_path)

    ml = args.ml or (spec.ml if spec else 0)
    if ml <= 0:
        import sys
        sys.exit(
            "Error: cannot determine ml. Either pass --ml or ensure spec.json "
            "exists in the simulation directory."
        )

    cna_records = None
    data_dir = sim_dir / 'impact_snaps'
    if not data_dir.exists():
        data_dir = sim_dir / 'data_files'
    if args.cna:
        import json
        cache_path = sim_dir / _CACHE_NAME
        if cache_path.exists():
            with open(cache_path) as f:
                cna_records = json.load(f)
            print(f"Loaded CNA from cache ({len(cna_records)} snapshots, no update).")
        else:
            print("No cna_cache.json found — skipping CNA plots.")
    elif not args.no_cna and data_dir.exists():
        if args.cna_run:
            stride = (spec.cna_stride if spec and spec.cna_stride > 0 else ml)
            cache_path = sim_dir / _CACHE_NAME
            cna_records = update_cna_cache(
                cache_path, data_dir, stride=stride, verbose=True,
                orientation=getattr(spec, 'orientation', None),
            )
            print(f"  CNA ready — {len(cna_records)} snapshots total.")
        else:
            stride = args.cna_stride if args.cna_stride > 0 else ml
            print(f"Computing CNA from {data_dir} (stride={stride}) ...")
            cna_records = load_cna_series(data_dir, stride=stride, verbose=True,
                                          orientation=getattr(spec, 'orientation', None))
            print(f"  Done — {len(cna_records)} snapshots analyzed.")
    elif not args.no_cna:
        print("impact_snaps/ (or data_files/) not found — skipping CNA analysis.")

    print("Generating plots ...")
    try:
        make_plots(sim_dir, spec=spec, ml=ml, cna_records=cna_records)
    except ImportError as e:
        print(f"Warning: skipping plots ({e})")

    if args.render:
        print("Rendering snapshots ...")
        try:
            from .render import render_phase_ends, render_ml_frames
            from .analysis import density
            from .analysis.plot import _spec_summary_str
            import matplotlib.pyplot as plt
            lat_a = float((sim_dir / 'lat_a.txt').read_text().strip())
            if render_ml_frames(sim_dir, ml, views=views, fixed_z=args.fixed_z):
                density.animate_render_density(sim_dir, spec, ml, lat_a,
                                               cna_records=cna_records)
                # stills of the first and last frames: render | density profile
                imps = density.movie_impacts(sim_dir, ml)
                for imp, stem, title in ((imps[0], 'render_density_initial', 'Initial surface'),
                                         (imps[-1], 'render_density_final', 'Final surface')):
                    fig = density.plot_render_density_frame(
                        sim_dir, spec, ml, lat_a, imp, title,
                        spec_summary=_spec_summary_str(spec) if spec else None)
                    if fig:
                        fig.savefig(sim_dir / f'{stem}.png', dpi=300, bbox_inches='tight')
                        plt.close(fig)
            else:
                print("  no impact_snaps/ snapshots found — skipping movie")
            if spec is not None and spec.phases:
                render_phase_ends(sim_dir, spec, ml, views=views, fixed_z=args.fixed_z)
                fig = density.plot_phase_end_render_density(
                    sim_dir, spec, ml, lat_a, spec_summary=_spec_summary_str(spec))
                if fig:
                    fig.savefig(sim_dir / 'phase_ends_render_density.png',
                                dpi=300, bbox_inches='tight')
                    plt.close(fig)
        except Exception as e:
            print(f"Warning: snapshot renders failed ({e})")

    print("Computing summary statistics ...")
    stats = analyze_run(sim_dir, spec=spec, ml=ml,
                        n_blocks=args.n_blocks, cna_records=cna_records)
    summary_path = sim_dir / 'summary.txt'
    write_summary(stats, summary_path)

    print(f"\nOutputs written to {sim_dir}:")
    for png in sorted(sim_dir.glob('*.png')):
        print(f"  {png.name}")
    print(f"  summary.txt")


def ale_main():
    """Entry point for diamond-etch-md-ale.

    ALE-etch (Atomic Layer Etching) requires exactly 2 phases defined in Python
    code, because CLI arguments cannot express multi-phase configurations.

    To use ALE-etch, use the Python API instead:

        from diamond_etch_md import SimSpec, CyclePhase, compute_ml, make_ale
        from pathlib import Path

        spec = SimSpec(
            orientation="100",
            surface="O_ether",
            ml=compute_ml("100", 8, 8),
            box_x=8, box_y=8, box_depth=5,
            phases=[
                CyclePhase(species="Ar", energy=30.0, fluence_ml=5),
                CyclePhase(species="O2", energy=20.0, fluence_ml=5,
                           flux_ratio=10, radical_energy=0.2),
            ],
            cycles=10,
            name="my_ale_sim",
        )
        make_ale(spec, Path("my_ale_sim"))
    """
    print(
        "diamond-etch-md-ale: ALE-etch requires specifying 2 phases in Python.\n"
        "Use the Python API: make_ale(spec, outdir) where spec.phases has exactly 2 entries.\n"
        "\n"
        "Example:\n"
        "    from diamond_etch_md import SimSpec, CyclePhase, compute_ml, make_ale\n"
        "    from pathlib import Path\n"
        "\n"
        "    spec = SimSpec(\n"
        "        orientation='100', surface='O_ether',\n"
        "        ml=compute_ml('100', 8, 8), box_x=8, box_y=8, box_depth=5,\n"
        "        phases=[\n"
        "            CyclePhase(species='Ar', energy=30.0, fluence_ml=5),\n"
        "            CyclePhase(species='O2', energy=20.0, fluence_ml=5,\n"
        "                       flux_ratio=10, radical_energy=0.2),\n"
        "        ],\n"
        "        cycles=10, name='my_ale_sim',\n"
        "    )\n"
        "    make_ale(spec, Path('my_ale_sim'))\n"
    )


def status_main():
    """Entry point for diamond-etch-md-status.

    Prints a status table for one or more simulation directories showing
    impact progress, queue state, and failure flags.

    Usage:
        diamond-etch-md-status [dir ...]

    With no arguments, searches the current directory and one level of
    subdirectories for simulation directories (those containing spec.json
    or ncarbon.txt).
    """
    import argparse
    import json
    import os
    import subprocess

    pp = argparse.ArgumentParser(
        description="Print progress and queue status for DiamondEtchMD simulations.",
    )
    pp.add_argument(
        "dirs", nargs="*", default=["."],
        help="Simulation directory or parent directory to search (default: .)",
    )
    args = pp.parse_args()

    def _is_sim_dir(d: Path) -> bool:
        return d.is_dir() and ((d / "ncarbon.txt").exists() or (d / "spec.json").exists())

    sim_dirs = []
    for raw in args.dirs:
        base = Path(raw)
        if _is_sim_dir(base):
            sim_dirs.append(base)
        else:
            for sub in sorted(base.iterdir()):
                if _is_sim_dir(sub):
                    sim_dirs.append(sub)

    if not sim_dirs:
        print("No simulation directories found.")
        return

    # Query squeue once for all jobs
    queue: dict = {}  # name -> list of (state, reason)
    try:
        user = os.environ.get("USER") or subprocess.check_output(["whoami"], text=True).strip()
        sq = subprocess.run(
            ["squeue", "-u", user, "-o", "%.100j %.2t %R", "--noheader"],
            capture_output=True, text=True, timeout=10,
        )
        for line in sq.stdout.splitlines():
            parts = line.split(None, 2)
            if len(parts) >= 2:
                jname, state = parts[0], parts[1]
                reason = parts[2].strip() if len(parts) > 2 else ""
                queue.setdefault(jname, []).append((state, reason))
    except Exception:
        pass

    def _queue_status(name: str) -> str:
        entries = queue.get(name, [])
        if not entries:
            return "not queued"
        states = {s for s, _ in entries}
        if "R" in states:
            return "running"
        non_dep = [r for _, r in entries if r != "Dependency"]
        return f"queued ({non_dep[0]})" if non_dep else "queued (after current)"

    rows = []
    for sd in sim_dirs:
        spec = {}
        spec_path = sd / "spec.json"
        if spec_path.exists():
            try:
                spec = json.loads(spec_path.read_text())
            except Exception:
                pass

        # Determine mode label and key fields from spec
        if spec.get("phases"):
            mode = "cycling"
            species_label = "/".join(p["species"] for p in spec["phases"])
            energy_label = "/".join(str(p["energy"]) for p in spec["phases"])
        elif spec.get("ion_mix"):
            mode = "multi-ion"
            species_label = "+".join(c["species"] for c in spec["ion_mix"])
            energy_label = "mix"
        else:
            mode = "rie" if (spec.get("flux_ratio", 0) or 0) > 0 else "ion"
            species_label = str(spec.get("species", "?"))
            energy_label = f"{spec.get('energy', '?')}eV"

        name = spec.get("name", "")
        ml = spec.get("ml", 0)
        end_fluence = spec.get("fluence", 0)

        # Fall back to config.lmp for ml/end_fluence
        config_path = sd / "config.lmp"
        if config_path.exists():
            try:
                for line in config_path.read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 4 and parts[1] == "ML" and parts[2] == "equal" and not ml:
                        ml = int(parts[3])
                    if len(parts) >= 4 and parts[1] == "end_fluence" and parts[2] == "equal" and not end_fluence:
                        end_fluence = int(parts[3])
            except Exception:
                pass

        total = ml * end_fluence if ml and end_fluence else 0

        # Read progress from ncarbon.txt
        n_done = 0
        nc_path = sd / "ncarbon.txt"
        if nc_path.exists():
            try:
                last = nc_path.read_text().strip().splitlines()[-1]
                n_done = int(last.split()[0])
            except Exception:
                pass

        failed = (sd / "LAMMPS_FAILED").exists()
        q_stat = _queue_status(name) if name else "?"

        if total > 0 and n_done >= total:
            status = "complete"
        elif failed and q_stat == "not queued":
            status = "FAILED"
        elif failed:
            status = f"FAILED + {q_stat}"
        else:
            status = q_stat

        pct = f"{n_done / total * 100:.1f}%" if total > 0 else "?"

        rows.append({
            "dir":     sd.name,
            "name":    name or "-",
            "mode":    mode,
            "species": species_label,
            "energy":  energy_label,
            "n_done":  str(n_done),
            "total":   str(total) if total else "?",
            "pct":     pct,
            "status":  status,
        })

    # Dynamic column widths
    cols = ["dir", "name", "mode", "species", "energy", "n_done", "total", "pct", "status"]
    headers = ["Directory", "Job name", "Mode", "Species", "Energy", "Done", "Total", "Progress", "Status"]
    widths = [max(len(h), max(len(r[c]) for r in rows)) for h, c in zip(headers, cols)]

    def fmt_row(vals):
        return "  ".join(v.ljust(w) if i < len(cols) - 1 else v for i, (v, w) in enumerate(zip(vals, widths)))

    print(fmt_row(headers))
    print("-" * (sum(widths) + 2 * (len(cols) - 1)))
    for r in rows:
        print(fmt_row([r[c] for c in cols]))


def view_main():
    """Entry point for diamond-etch-md-view.

    Creates (or refreshes) a viewing/ directory inside each simulation run folder,
    populating it with symlinks to the first and last N ion-impact and radical dumps
    from etch_event_trajs/.  Re-running clears old links before creating new ones.

    Dump patterns recognised:
        ion      — event_dump_<N>.dump   (digit immediately after event_dump_)
        radical  — event_dump_n*.dump    (non-burst)
                   event_dump_burst_*.dump (burst mode)

    Usage:
        diamond-etch-md-view [run_dir ...] [-n N]
    """
    import argparse
    import re

    vp = argparse.ArgumentParser(
        description="Symlink the first and last N ion and radical dump files into <run_dir>/viewing/.",
    )
    vp.add_argument(
        "run_dirs", nargs="*", default=["."],
        help="Simulation run directory/directories (default: current directory)",
    )
    vp.add_argument(
        "-n", "--num", type=int, default=5,
        help="Number of first+last dumps to link for each type (default: 5)",
    )
    args = vp.parse_args()

    _ion_pat = re.compile(r"^event_dump_\d+\.dump$")

    def _first_and_last(dumps, n):
        """Return first n + last n, deduplicated, preserving order."""
        seen = set()
        out  = []
        for p in dumps[:n] + dumps[-n:]:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    for raw in args.run_dirs:
        run_dir = Path(raw).resolve()
        trajs   = run_dir / "etch_event_trajs"
        viewing = run_dir / "viewing"

        if not trajs.is_dir():
            print(f"{run_dir.name}: no etch_event_trajs/ found, skipping")
            continue

        viewing.mkdir(exist_ok=True)

        for link in viewing.iterdir():
            if link.is_symlink():
                link.unlink()

        all_dumps = sorted(trajs.glob("event_dump_*.dump"), key=lambda p: p.stat().st_mtime)

        ion_dumps     = [p for p in all_dumps if _ion_pat.match(p.name)]
        radical_dumps = [p for p in all_dumps if not _ion_pat.match(p.name)]

        selected = _first_and_last(ion_dumps, args.num) + _first_and_last(radical_dumps, args.num)

        for src in selected:
            (viewing / src.name).symlink_to(src)

        n_ion = len(_first_and_last(ion_dumps, args.num))
        n_rad = len(_first_and_last(radical_dumps, args.num))
        print(
            f"{run_dir.name}: viewing/ refreshed — "
            f"{n_ion} ion, {n_rad} radical dumps (first+last {args.num})"
        )


def render_main():
    """Entry point for diamond-etch-md-render.

    Renders a LAMMPS dump file to an mp4 video using an OVITO session file for
    visualization settings (modifiers, camera, colors).  Runs locally in
    parallel (good for vis nodes) or submits a SLURM batch job.

    Usage:
        diamond-etch-md-render dump.dump
        diamond-etch-md-render dump.dump --preset standard
        diamond-etch-md-render dump.dump --config scene.ovito
        diamond-etch-md-render dump.dump --config scene.ovito --frames 200
        diamond-etch-md-render dump.dump --config scene.ovito --interactive
        diamond-etch-md-render dump.dump --config scene.ovito --slurm --cores 32
        diamond-etch-md-render --list-presets
    """
    import os, sys
    from ._tools import conda_lib
    _lib = conda_lib(sys.executable)      # OVITO's Qt needs the env's libs first (conda only)
    if _lib and _lib not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        os.environ["LD_LIBRARY_PATH"] = _lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        os.execv(sys.executable, [sys.executable] + sys.argv)

    import argparse, warnings
    from .render import render_local, render_slurm, patch_ovito_scene, interactive_adjust

    rp = argparse.ArgumentParser(
        description="Render a LAMMPS dump file to mp4 via OVITO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    rp.add_argument("dump", help="LAMMPS dump file to render")
    rp.add_argument(
        "--config", default=None, metavar="OVITO_FILE",
        help="OVITO session file (.ovito) with pipeline/camera settings "
             "(default: use --preset)",
    )
    rp.add_argument(
        "--preset", default="standard", metavar="NAME",
        help="Bundled OVITO preset name (default: standard). Ignored when --config is given.",
    )
    rp.add_argument(
        "--list-presets", action="store_true", dest="list_presets",
        help="List available bundled presets and exit",
    )
    rp.add_argument(
        "--output", default=None, metavar="FILE",
        help="Output video path (default: <dump_dir>/<dump_stem>.mp4)",
    )
    rp.add_argument(
        "--fps", type=int, default=15,
        help="Frames per second in output video (default: 15)",
    )
    rp.add_argument(
        "--stride", type=int, default=1, metavar="N",
        help="Render every Nth dump frame (default: 1 = all)",
    )
    rp.add_argument(
        "--start-frame", type=int, default=0, dest="start_frame", metavar="N",
        help="First dump frame to include (default: 0)",
    )
    rp.add_argument(
        "--end-frame", type=int, default=None, dest="end_frame", metavar="N",
        help="Last dump frame to include, inclusive (default: last)",
    )
    rp.add_argument(
        "--frames", type=int, default=None, metavar="N",
        help="Render only the first N frames (shorthand for --end-frame N-1)",
    )
    rp.add_argument(
        "--interactive", action="store_true",
        help="Render first+last frames and prompt for zoom/z adjustments before full render",
    )
    rp.add_argument(
        "--cores", type=int, default=None,
        help="Parallel workers (default: 4 local, 16 SLURM)",
    )
    rp.add_argument(
        "--slurm", action="store_true",
        help="Submit as a SLURM batch job instead of running locally",
    )
    rp.add_argument(
        "--account", default="dgraves",
        help="SLURM account (default: dgraves)",
    )
    rp.add_argument(
        "--wall-hours", type=int, default=1, dest="wall_hours",
        help="SLURM wall-clock limit in hours (default: 1)",
    )
    rp.add_argument(
        "--mem", type=int, default=32, metavar="GB",
        help="SLURM memory request in GB (default: 32)",
    )
    args = rp.parse_args()

    _pkg_configs = Path(__file__).parent / "ovito_configs"

    # Handle --list-presets before requiring a dump file
    if args.list_presets:
        presets = sorted(p.stem for p in _pkg_configs.glob("*.ovito"))
        print("Available presets:")
        for name in presets:
            print(f"  {name}")
        return

    dump_arg = Path(args.dump)                 # keep original (may be a symlink)
    dump     = dump_arg.resolve()              # real path for OVITO to read

    # Resolve config: explicit --config overrides --preset
    if args.config:
        config = Path(args.config).resolve()
    else:
        config = _pkg_configs / f"{args.preset}.ovito"
        if not config.exists():
            available = sorted(p.stem for p in _pkg_configs.glob("*.ovito"))
            print(f"Error: preset '{args.preset}' not found. Available: {available}")
            return

    if args.output:
        output  = Path(args.output).resolve()
        viz_dir = output.parent
    else:
        # Put the visualization dir next to where the dump *appears* (symlink
        # location), not next to the real file it points to.
        viz_dir = (dump_arg.parent / (dump_arg.stem + "_visualization")).resolve()
        output  = viz_dir / (dump_arg.stem + ".mp4")
    viz_dir.mkdir(parents=True, exist_ok=True)

    if not dump.exists():
        print(f"Error: dump file not found: {dump}")
        return
    if not config.exists():
        print(f"Error: ovito config not found: {config}")
        return

    # Determine frame list
    import tempfile
    _tmp = tempfile.NamedTemporaryFile(suffix=".ovito", delete=False)
    _tmp.close()
    patched = Path(_tmp.name)
    patch_ovito_scene(config, patched)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import ovito
        ovito.scene.load(str(patched))
        p = ovito.scene.pipelines[0]
        p.source.load(str(dump))
        total      = p.source.num_frames
        _vp0       = ovito.scene.viewports.active_vp
        base_fov   = float(_vp0.fov)
        base_cam_z = float(_vp0.camera_pos[2])
        _rs        = ovito.scene.render_settings
        size_from_file = tuple(_rs.size)

    end = args.end_frame
    if args.frames is not None:
        end = args.frames - 1
    if end is None or end >= total:
        end = total - 1

    start_fr = args.start_frame
    end_fr   = min(end, total - 1)
    stride   = args.stride

    size_override = None   # None = use size embedded in .ovito file

    # Show frame count + duration; let user adjust stride, fps, and resolution before committing
    print(f"\n  Dump: {dump.name}  ({total} frames total)")
    print(f"  Config: {config.name}")
    while True:
        frames_to_render = list(range(start_fr, end_fr + 1, stride))
        duration = len(frames_to_render) / args.fps
        mins, secs = divmod(duration, 60)
        cur_size = size_override if size_override else size_from_file
        print(f"  Frames : {len(frames_to_render)}  "
              f"(every {stride}th, indices {frames_to_render[0]}–{frames_to_render[-1]})")
        print(f"  Video  : {duration:.1f}s  ({int(mins)}m {secs:.0f}s)  @ {args.fps} fps")
        print(f"  Size   : {cur_size[0]}×{cur_size[1]} px")
        try:
            raw_stride = input(f"  Stride [{stride}]    (enter to keep): ").strip()
            raw_fps    = input(f"  FPS    [{args.fps}] (enter to keep): ").strip()
            raw_size   = input(f"  Size   [{cur_size[0]}x{cur_size[1]}] (enter to keep, or WxH): ").strip()
        except EOFError:
            break
        if not raw_stride and not raw_fps and not raw_size:
            break
        if raw_stride:
            try:
                v = int(raw_stride)
                if v >= 1:
                    stride = v
                else:
                    print("  Stride must be ≥ 1.")
            except ValueError:
                print("  Invalid stride — enter a positive integer.")
        if raw_fps:
            try:
                v = int(raw_fps)
                if v >= 1:
                    args.fps = v
                else:
                    print("  FPS must be ≥ 1.")
            except ValueError:
                print("  Invalid fps — enter a positive integer.")
        if raw_size:
            try:
                w, h = [int(x) for x in raw_size.lower().split("x")]
                if w > 0 and h > 0:
                    size_override = (w, h)
                else:
                    print("  Both dimensions must be > 0.")
            except (ValueError, TypeError):
                print("  Invalid size — enter as WxH (e.g. 1920x1080).")

    # Auto-compute z shift: place the highest diamond-structured carbon atom 10% from
    # the top of the frame.  Uses the scene pipeline so IdentifyDiamondModifier runs.
    # Zoom stays at 1.0 (scene camera width already correct; user adjusts interactively).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import numpy as np

        def _highest_diamond_z(frame_idx):
            data = p.compute(frame=frame_idx)
            z    = data.particles.positions[:, 2]
            try:
                types  = data.particles['Particle Type'].array
                struct = data.particles['Structure Type'].array
                diam_z = z[(types == 1) & (struct >= 1)]
                if len(diam_z) > 0:
                    return float(diam_z.max())
            except Exception:
                pass
            return float(np.percentile(z, 95))

        zdiam_0 = _highest_diamond_z(frames_to_render[0])
        zdiam_l = _highest_diamond_z(frames_to_render[-1])

    # Place the crystalline/amorphous interface (highest diamond C) near the
    # bottom of the frame and track it as the surface etches downward.
    #
    # Viewport geometry (empirically calibrated from rendered frames):
    #   - Higher atom z → higher in image (Z not inverted)
    #   - Positive z_shift lifts camera → viewing window rises → atom moves DOWN in frame
    #   - Orbit center ≈ bounding-box z midpoint; fov_eff ≈ 2.42 × vp.fov
    #   - fraction_from_bottom = 0.5 + (zdiam − z_orbit) / fov_eff
    #
    # Solve for z_shift so zdiam_0 lands at BOT_FRAC from the bottom:
    #   z_shift = (fraction_current − BOT_FRAC) × fov_eff
    BOT_FRAC     = 0.15
    # fov_eff ≈ vp.fov: the reported fov is the full visible height in world units.
    # z_orbit: use simulation cell midpoint (more stable than particle bbox).
    # Positive z_shift lifts camera → viewport window rises → atoms appear lower.
    fov_eff      = base_fov
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _d0      = p.compute(frame=frames_to_render[0])
        _cell    = _d0.cell.matrix          # (3,4): cols 0-2 = cell vectors, col 3 = origin
        z_lo     = float(_cell[2, 3])
        z_hi     = float(_cell[2, 3] + _cell[2, 2])
        z_orbit  = (z_lo + z_hi) / 2
    frac_0       = 0.5 + (zdiam_0 - z_orbit) / fov_eff
    auto_zoom_start = 1.0
    auto_zoom_end   = 1.0
    auto_z_start = (frac_0 - BOT_FRAC) * fov_eff
    auto_z_end   = auto_z_start + (zdiam_l - zdiam_0)
    print(f"  Camera: pos_z={base_cam_z:.3f}  fov={base_fov:.4f}")
    print(f"  Cell z: {z_lo:.1f} → {z_hi:.1f}  orbit_z={z_orbit:.1f}")
    print(f"  Highest diamond C: {zdiam_0:.3f} → {zdiam_l:.3f}  (Δ={zdiam_l-zdiam_0:+.3f})")
    print(f"  Auto z_shift: {auto_z_start:.2f} → {auto_z_end:.2f} Å  "
          f"(predicted surface at ~{frac_0:.0%}→{BOT_FRAC:.0%} from bottom)")

    # Interactive camera adjustment (auto values as starting defaults)
    zoom_start, zoom_end = auto_zoom_start, auto_zoom_end
    z_start, z_end       = auto_z_start, auto_z_end
    if args.interactive:
        preview_dir = viz_dir
        zoom_start, z_start, zoom_end, z_end = interactive_adjust(
            patched, dump, preview_dir,
            f_first=frames_to_render[0], f_last=frames_to_render[-1],
            zoom_start_default=auto_zoom_start, z_start_default=auto_z_start,
            zoom_end_default=auto_zoom_end,     z_end_default=auto_z_end)

    patched.unlink(missing_ok=True)

    # Final confirmation
    print(f"\n  Output : {output}")
    try:
        ans = input("  Proceed? [y/n]: ").strip().lower()
    except EOFError:
        ans = "y"
    if ans not in ("y", "yes", ""):
        print("  Cancelled.")
        return

    if args.slurm:
        cores = args.cores or 16
        render_slurm(dump, config, output,
                     fps=args.fps, cores=cores,
                     frames_to_render=frames_to_render,
                     zoom_start=zoom_start, zoom_end=zoom_end,
                     z_start=z_start, z_end=z_end,
                     size=size_override,
                     account=args.account, wall_hours=args.wall_hours,
                     mem_gb=args.mem)
    else:
        cores = args.cores or 4
        render_local(dump, config, output,
                     fps=args.fps, cores=cores,
                     frames_to_render=frames_to_render,
                     zoom_start=zoom_start, zoom_end=zoom_end,
                     z_start=z_start, z_end=z_end,
                     size=size_override)


def check_sticking_main():
    """Entry point for diamond-etch-md-check-sticking.

    Reads etch_products.txt and ncarbon.txt from a simulation directory and
    reports per-ML radical reflection rates.  Writes RADS_REFLECTING if any
    monolayer has ≥ threshold reflection rate, removes it if all are below.
    """
    import argparse
    from .analysis.sticking import check_radical_reflecting

    ap = argparse.ArgumentParser(
        description="Check radical reflection rate and write RADS_REFLECTING warning.",
    )
    ap.add_argument(
        "sim_dir", nargs="?", default=".",
        help="Simulation directory (default: current directory)",
    )
    ap.add_argument(
        "--ml", type=int, default=0, metavar="N",
        help="Atoms per monolayer (default: read from spec.json)",
    )
    ap.add_argument(
        "--threshold", type=float, default=0.95, metavar="F",
        help="Reflection fraction threshold for warning (default: 0.95)",
    )
    args = ap.parse_args()

    result = check_radical_reflecting(args.sim_dir, ml=args.ml, threshold=args.threshold)

    stats = result["ml_stats"]
    if not stats:
        print("No complete monolayer data found.")
        return

    print(f"ML  {'Total':>6}  {'Reflect':>7}  {'Rate':>7}")
    print("-" * 30)
    for s in stats:
        rate = f"{s['reflect_frac']*100:.1f}%" if s["reflect_frac"] is not None else "  N/A"
        flag = " ← WARNING" if s in result["bad_bins"] else ""
        print(f"{s['ml_number']:>2}  {s['n_total']:>6}  {s['n_reflect']:>7}  {rate:>7}{flag}")

    if result["wrote_warning"]:
        print(f"\nWrote RADS_REFLECTING in {Path(args.sim_dir).resolve()}")
    elif result["bad_bins"]:
        print("\nRADS_REFLECTING updated.")
    else:
        print("\nAll MLs below reflection threshold — no warning file.")


if __name__ == "__main__":
    main()
