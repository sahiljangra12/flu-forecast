"""Shared constants used by every model."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# The 23 quantiles FluSight asks for.
QUANTILES = np.array(
    [0.01, 0.025] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.975, 0.99]
)
# Horizon h = week ending (reference date + 7h days). Latest data is the week ending
# reference date - 7 days, so horizon h is h + 1 weeks past the last observation.
HORIZONS = [0, 1, 2, 3]
N_STEPS = 4

# Hospital reporting to NHSN was voluntary between these weeks, so counts are incomplete.
GAP_START = pd.Timestamp("2024-05-04")
GAP_END = pd.Timestamp("2024-11-02")

# Models work on the fourth root of the weekly rate per 100k (variance-stabilising).
POWER = 0.25
COUNT_OFFSET = 0.5
# Flu's share of emergency-department visits (in percent) gets the same fourth-root transform.
ED_OFFSET = 0.05
