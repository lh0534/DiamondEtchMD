"""Locate external programs/interpreters so a plain `pip install` is enough.

ffmpeg_exe():    imageio-ffmpeg's static binary, else the system ffmpeg.
ovito_python():  interpreter used for OVITO render subprocesses.
ovito_env():     environment for that subprocess.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Della's shared anaconda: fallback for installs made before OVITO was a dependency
# (OVITO was installed with `pip install --user` for this interpreter).
_ANACONDA_PYTHON = "/usr/licensed/anaconda3/2024.10/bin/python3"


def ffmpeg_exe(required=True):
    """imageio-ffmpeg's static binary (has libx264) first; the system ffmpeg may lack it
    (Della's /usr/bin/ffmpeg only has libopenh264, which fails on matplotlib movies)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe or not required:
        return exe
    raise RuntimeError("ffmpeg not found: `pip install imageio-ffmpeg` or install ffmpeg")


def _has_ovito(python):
    if python == sys.executable:
        return importlib.util.find_spec("ovito") is not None
    try:
        return subprocess.run([python, "-c", "import importlib.util as u, sys; "
                               "sys.exit(u.find_spec('ovito') is None)"],
                              capture_output=True, timeout=60).returncode == 0
    except Exception:
        return False


def ovito_python():
    """This interpreter if it has OVITO (the normal pip-install case), else Della's anaconda."""
    if _has_ovito(sys.executable):
        return sys.executable
    if Path(_ANACONDA_PYTHON).exists() and _has_ovito(_ANACONDA_PYTHON):
        return _ANACONDA_PYTHON
    raise RuntimeError(
        f"OVITO is not installed for {sys.executable}.\n"
        f"Reinstall DiamondEtchMD (it now depends on ovito) or run:\n"
        f"    {sys.executable} -m pip install ovito")


def conda_lib(python):
    """<prefix>/lib of a conda/anaconda interpreter (None otherwise).  Put first on
    LD_LIBRARY_PATH so OVITO's Qt libs resolve against the env's libraries, not the
    OS ones (avoids e.g. the libgssapi_krb5 'undefined symbol' error)."""
    prefix = Path(python).resolve().parents[1]
    return str(prefix / "lib") if (prefix / "conda-meta").is_dir() else None


def _qt_plugins(python):
    """PySide6's own Qt plugin dir for `python` (None if not found)."""
    code = ("import importlib.util as u, os; s = u.find_spec('PySide6'); "
            "print(os.path.join(os.path.dirname(s.origin), 'Qt', 'plugins') if s else '')")
    try:
        if python == sys.executable:
            spec = importlib.util.find_spec("PySide6")
            out = str(Path(spec.origin).parent / "Qt" / "plugins") if spec else ""
        else:
            out = subprocess.run([python, "-c", code], capture_output=True, text=True,
                                 timeout=60).stdout.strip()
    except Exception:
        return None
    return out if out and Path(out, "platforms").is_dir() else None


def ovito_env(python):
    env = dict(os.environ)
    # Anaconda ships bin/qt.conf pointing Qt at its own (Qt5) plugins, so pip OVITO's
    # Qt6 cannot find the xcb platform plugin.  Point Qt at PySide6's plugins.
    plugins = _qt_plugins(python)
    if plugins:
        env["QT_PLUGIN_PATH"] = plugins
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(Path(plugins) / "platforms")
    lib = conda_lib(python)
    if lib and lib not in env.get("LD_LIBRARY_PATH", "").split(":"):
        env["LD_LIBRARY_PATH"] = lib + ":" + env.get("LD_LIBRARY_PATH", "")
    if python != sys.executable:          # a different interpreter must not see ours
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
    return env
