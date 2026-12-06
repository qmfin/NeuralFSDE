"""
Schedules (a), (c) and (d) of Section 4.3 on the American SPY quotes: a cold-start calibration by least-squares
Monte Carlo (calibrate_american.py) of every model on every trading day, saved to
results/SPY/<schedule>/<model><tag>__<day>.pkl. Schedule (b) re-prices the schedule-(a) fits (eval_oos.py).

    python run_american_calibrate.py --schedule a                     # rb rh nsde nfsde (Table 2)
    python run_american_calibrate.py --schedule a --models pdv        # PDV (pdv.py)
    python run_american_calibrate.py --schedule c --models nsde_noanchor nfsde_noanchor
    python run_american_calibrate.py --schedule a --models nsde --sigma-max-mag 6 --every-k-days 8 --tag _cap6

The neural models use the diffusion bound c = 3 (Neural FSDE) or 12 (Neural SDE) unless --sigma-max-mag is given.
The seed hashes the trading day and the model name, not the tag.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate import sweep_main  # noqa: E402

if __name__ == "__main__":
    sweep_main(american=True, description=__doc__.strip().split("\n\n")[0], default_workers=2)
