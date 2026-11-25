"""Where sim2real reads and writes files that are not in git (result folders of earlier runs, fitted models, prepared data).

Each folder is set by an environment variable, else by the config file, else a default:

    SIM2REAL_RESULTS      dated result folders of this project (<YYYY-MM-DD>-<name>/)   default ~/sim2real_results
    SIM2REAL_LOC_RESULTS  result folders of the 2D-localization work (real-room map)    default ~/localization_results
    SIM2REAL_PREP         another checkout's sysid/out/prep (validation harness)         default none (optional())

Config file: $SIM2REAL_CONFIG, else ~/.config/sim2real/paths.env. KEY=VALUE lines (``#`` comments; ``~`` and $VARS are
expanded), the same format as ``paths.env.example`` at the top of this repo, so a shell can ``source`` it too.
Files in the repo that store such a path (yaml provenance fields, session files) write it as ``${SIM2REAL_RESULTS}/<folder>``;
``expand()`` turns that into the real folder and ``portable()`` does the reverse.
"""
from __future__ import annotations

import os

DEFAULTS = {"SIM2REAL_RESULTS": "~/sim2real_results", "SIM2REAL_LOC_RESULTS": "~/localization_results"}


def _config() -> dict:
    path = os.path.expanduser(os.environ.get("SIM2REAL_CONFIG") or "~/.config/sim2real/paths.env")
    out = {}
    if os.path.isfile(path):
        for line in open(path):
            line = line.split("#", 1)[0].strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


def folder(key: str) -> str:
    """The folder for SIM2REAL_RESULTS or SIM2REAL_LOC_RESULTS: environment, then config file, then default."""
    v = os.environ.get(key) or _config().get(key) or DEFAULTS[key]
    return os.path.abspath(os.path.expanduser(os.path.expandvars(v)))


def optional(key: str) -> str:
    """A folder without a default (SIM2REAL_PREP): environment, then config file, else ""."""
    v = os.environ.get(key) or _config().get(key) or ""
    return os.path.abspath(os.path.expanduser(os.path.expandvars(v))) if v else ""


def results(*parts: str) -> str:
    """$SIM2REAL_RESULTS/<parts...>"""
    return os.path.join(folder("SIM2REAL_RESULTS"), *parts)


def loc_results(*parts: str) -> str:
    """$SIM2REAL_LOC_RESULTS/<parts...>"""
    return os.path.join(folder("SIM2REAL_LOC_RESULTS"), *parts)


def expand(text: str) -> str:
    """Replace ${SIM2REAL_RESULTS} and ${SIM2REAL_LOC_RESULTS} (also without braces) and a leading ~ in a stored path."""
    for k in DEFAULTS:
        text = text.replace("${%s}" % k, folder(k)).replace("$" + k, folder(k))
    return os.path.expanduser(text)


def portable(path: str) -> str:
    """Reverse of expand() for paths written into files: <results folder>/x -> ${SIM2REAL_RESULTS}/x."""
    path = os.path.abspath(path)
    for k in DEFAULTS:
        f = folder(k)
        if path == f or path.startswith(f + os.sep):
            return "${%s}" % k + path[len(f):]
    return path
