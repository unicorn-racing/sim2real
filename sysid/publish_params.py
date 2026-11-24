#!/usr/bin/env python3
"""Publish the fitted vehicle parameters to the simulator, or check that it has the current ones.

    python sysid/publish_params.py <sim checkout>            # copy out/vehicle_params*.yaml -> <sim>/unicorn_sim/params/
    python sysid/publish_params.py <sim checkout> --check    # exit 1 if the simulator's copies differ

sysid/out/ holds the fit outputs (their provenance fields name result folders as ``${SIM2REAL_RESULTS}/<folder>``, s2r_paths.py);
the simulator ships a copy in which those are written as ``<lab results>/<folder>``. Nothing else is changed.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ("vehicle_params.yaml", "vehicle_params_v2.yaml")
INTERNAL = re.compile(r"\$\{SIM2REAL_RESULTS\}/")


def published(text: str) -> str:
    return INTERNAL.sub("<lab results>/", text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim", help="checkout of the sim repo")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    dst_dir = os.path.join(a.sim, "unicorn_sim", "params")
    bad = 0
    for name in FILES:
        src = published(open(os.path.join(HERE, "out", name)).read())
        dst = os.path.join(dst_dir, name)
        same = os.path.isfile(dst) and open(dst).read() == src
        if a.check:
            print(f"{'same' if same else 'DIFFERENT'}: {name}")
            bad += not same
        elif not same:
            open(dst, "w").write(src)
            print(f"wrote {dst}")
        else:
            print(f"unchanged: {dst}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
