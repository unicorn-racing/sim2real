"""The single-track model lives in the simulator (repo `sim`, `unicorn_sim/sim/single_track_model.py`); this module
re-exports it so that `from single_track_model import SingleTrackModel` keeps working in sysid/ and scripts/validate/.

    from single_track_model import SingleTrackModel
    car = SingleTrackModel("sysid/out/vehicle_params.yaml", condition="normal")

Change the model in `sim` only (one copy). The fitted parameters are written here (sysid/out/) and published to the
simulator with `python sysid/publish_params.py <sim checkout>`.
"""
from unicorn_sim.sim.single_track_model import *  # noqa: F401,F403
from unicorn_sim.sim.single_track_model import G, K_REF, CONDITION_ALIASES, SingleTrackModel, _mf  # noqa: F401
