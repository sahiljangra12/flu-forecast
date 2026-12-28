"""Weekly release selection. Keep the original v2 ensemble as a separate, reusable input."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from contextlib import nullcontext

import numpy as np
import pandas as pd

from flu.common import HORIZONS, QUANTILES, ROOT

VERSIONS = {"full": "trio_v31", "lite": "trio_v31_lite", "v2": "ensemble"}
LABELS = {"trio_v31": "v3.1 Full", "trio_v31_lite": "v3.1 Lite", "ensemble": "v2"}
PIN = {
    "model.py": "72aadfc31da4f145c13a74eed190116cc84e4e12b94c62935940010acfb0022c",
    "experts.py": "33bfb9b18208516739b7e3051c6f04f925d6d7019bfd373e5b5b75edf0ea0508",
    "inputs_v3.py": "1ef4d1aa4d8c39ddfb711bc7bc8bfc36bb900894858596a070d57c3ebb6f67d0",
}


def choose_engine(name, home):
    """An explicitly selected model must succeed. Never silently relabel a fallback."""
    if name == "auto":
        name = "full" if home else "v2"
    if name not in VERSIONS:
        raise ValueError("Unknown forecast engine")
    if name != "v2" and not home:
        raise ValueError("Set TRIO_V31_HOME to the extracted Trio-v3.1 folder, or select --engine v2.")
    return name


def selected_model(models):
    present = set(models)
    candidates = present & {"trio_v31", "trio_v31_lite"}
    if len(candidates) > 1 or "ensemble" not in present:
        raise ValueError("Ambiguous or missing weekly forecast")
    return next(iter(candidates), "ensemble")


def validate_components(frame, ref, locations):
    """Reject mixed dates, partial grids, non-integers and crossed quantiles before use."""
    if set(frame.model) != {"ensemble", "bayes", "gbm", "nn"}:
        raise ValueError("Expected four original v2 streams")
    if (set(frame.reference_date) != {str(ref.date())} or ref.dayofweek != 5 or
            set(frame.target) != {"wk inc flu hosp"} or set(frame.output_type) != {"quantile"}):
        raise ValueError("Incorrect reference date, target or output type")
    end = ref + pd.to_timedelta(frame.horizon * 7, unit="D")
    if not (frame.target_end_date == end.dt.strftime("%Y-%m-%d")).all():
        raise ValueError("Mismatched target week")
    data = frame.assign(q=pd.to_numeric(frame.output_type_id))
    index = pd.MultiIndex.from_product([["ensemble", "bayes", "gbm", "nn"], locations, HORIZONS, QUANTILES])
    values = data.set_index(["model", "location", "horizon", "q"]).value
    if not values.index.is_unique or len(values) != len(index):
        raise ValueError("Incomplete or duplicate component grid")
    a = values.reindex(index).to_numpy(float).reshape(-1, len(QUANTILES))
    if (not np.isfinite(a).all() or (a < 0).any() or (a % 1 != 0).any() or (np.diff(a) < 0).any()):
        raise ValueError("Invalid component values or missing quantiles")


def install_private(home, dest):
    """Copy only the three verified model modules. Never execute code supplied by a weekly file."""
    path = Path(home).expanduser()
    with (ZipFile(path) if path.is_file() else nullcontext(None)) as bundle:
        for name, digest in PIN.items():
            if bundle is None:
                content = (path / name).read_bytes()
            else:
                entry = bundle.getinfo(f"Trio-v3.1/{name}")
                if entry.file_size > 100000:
                    raise ValueError("Unexpected module size")
                content = bundle.read(entry)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected v3.1 source in {name}. Use the verified release.")
            (dest / name).write_bytes(content)


def candidate(frame, ref, engine, home, root=ROOT):
    """Make the current v2 table visible to the read-only model in a disposable directory."""
    with TemporaryDirectory(prefix="trio-week-") as tmp:
        w = Path(tmp)
        install_private(home, w)
        (w / "data").mkdir()
        subs = w / "results" / "submissions"
        subs.mkdir(parents=True)
        for name in ("locations.csv", "hosp_vintages.parquet", "ed_vintages.parquet"):
            shutil.copyfile(root / "data" / name, w / "data" / name)
        for name in ("ensemble", "nn", "gbm", "bayes"):
            name = f"forecasts_{name}.parquet"
            shutil.copyfile(root / "results" / name, w / "results" / name)
        for path in (root / "results" / "submissions").glob("????-??-??-all-models.csv"):
            if path.name[:10] < str(ref.date()):
                shutil.copyfile(path, subs / path.name)
        frame.to_csv(subs / f"{ref.date()}-all-models.csv", index=False)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, "-I", "-c", _INFER, str(ref.date()), engine],
                       cwd=w, env=env, check=True)
        with np.load(w / "output.npz", allow_pickle=False) as output:
            loc, q, y = output["locations"], output["q"], output["forecast"]
            if (str(output["ref"]) != str(ref.date()) or y.shape != (53, 4, 23)
                    or not np.array_equal(q, QUANTILES) or set(loc) != set(frame.location)
                    or len(loc) != 53 or not np.issubdtype(y.dtype, np.integer)
                    or (y < 0).any() or (np.diff(y, axis=-1) < 0).any()):
                raise ValueError("Invalid v3.1 forecast grid")
            idx = pd.MultiIndex.from_product([loc, HORIZONS, q])
            out = frame[frame.model == "ensemble"].copy()
            keys = pd.MultiIndex.from_arrays([out.location, out.horizon, out.output_type_id.astype(float)])
            out["value"] = pd.Series(y.ravel(), index=idx).reindex(keys).to_numpy()
            out["model"] = VERSIONS[engine]
            return out


_INFER = """
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from inputs_v3 import Q, from_checkout
from model import generate
z = from_checkout('.', sys.argv[1])
r = generate(z, latest_only=True, lite=sys.argv[2]=='lite')
np.savez('output.npz', ref=r.refs[-1], locations=z['loc'], q=Q, forecast=r.forecasts[-1])
"""


def select(frame, ref, engine, home=None, root=ROOT):
    locs = pd.read_csv(root / "data" / "locations.csv", dtype={"location": str})
    if len(locs) != 53 or locs.location.nunique() != 53:
        raise ValueError("Expected all 53 forecast locations")
    validate_components(frame, ref, locs.location.tolist())
    if engine != "v2":
        extra = candidate(frame, ref, engine, home, root)
        frame = pd.concat([frame, extra], ignore_index=True)
    selected = selected_model(frame.model)
    if selected != VERSIONS[engine]:
        raise ValueError("Selected release does not match requested engine")
    return frame, frame[frame.model == selected].drop(columns="model").copy()
