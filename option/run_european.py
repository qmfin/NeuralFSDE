"""
Schedules (a), (c) and (d) of Section 4.3 on the European SPXW quotes: a cold-start calibration (calibrate.py) of
every model on every trading day, saved to results/SPXW/<schedule>/<model><tag>__<day>.pkl. Schedule (b) re-prices
the schedule-(a) fits (eval_oos.py).

    python run_european.py --schedule a                     # rb rh nsde nfsde (Table 2)
    python run_european.py --schedule a --models pdv        # PDV, with option/data/spx_history.csv (pdv.py)
    python run_european.py --schedule d --models nsde_noanchor nfsde_noanchor
    python run_european.py --schedule a --models nsde nsde_noanchor --sigma-max-mag 3 --tag _cap3
    python run_european.py --schedule a --models rb rh nfsde --n-steps 200 --tag _n200

The neural models use the diffusion bound c = 3 (Neural FSDE) or 12 (Neural SDE) unless --sigma-max-mag is given.
The seed hashes the trading day and the model name, not the tag, so a tagged run repeats the random numbers of the
untagged one.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate import sweep_main  # noqa: E402

if __name__ == "__main__":
    sweep_main(american=False, description=__doc__.strip().split("\n\n")[0], default_workers=4)
