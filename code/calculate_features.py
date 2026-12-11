from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, lombscargle
from scipy.interpolate import BSpline


FEATURES = [
    "mct_cos", "mct_sin", "peak_cos", "peak_sin", "amplitude",
    "trough_duration", "epidemic_duration", "peak_to_mean", "logv_mean",
    "logv_sd", "logv_skew", "logv_excess_kurt", "peak_week_rbar", "mct_rbar",
    "onset_to_peak_duration_mean", "peak_to_trough_duration_mean",
    *[f"spline_c{i}" for i in range(8)], "ls_annual_power",
    "ls_semiannual_power", "ls_peak_period", "n_peaks",
]
KEYS = ["country", "location"]


def calculate_features(
    weekly: pd.DataFrame,
    metadata: pd.DataFrame,
    year_definition: str,
    output_dir: str | Path,
):
    if year_definition not in ("january_december", "july_june"):
        raise ValueError("Invalid year_definition")
    notebook_path = Path(__file__).with_name("2_feature_calculation.ipynb")
    if not notebook_path.exists():
        raise FileNotFoundError(f"Feature notebook required beside script: {notebook_path}")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = weekly.copy()
    data["date"] = pd.to_datetime(data["date"])
    if year_definition == "july_june":
        data["year"] = data["season_year"].astype(int)
        data["week"] = data["iso_week"].astype(int)
    else:
        data["year"] = data["iso_year"].astype(int)
        data["week"] = data["iso_week"].astype(int)
    data = data.sort_values(KEYS + ["date"]).reset_index(drop=True)
    meta = metadata.copy().rename(
        columns={"kg_class": "koppen_class", "kg_major": "koppen_major"}
    )
    meta = meta.loc[:, ~meta.columns.duplicated()].drop_duplicates(KEYS).set_index(KEYS)
    study_index = pd.MultiIndex.from_frame(data[KEYS].drop_duplicates())
    namespace = {
        "__name__": "__feature_notebook__",
        "np": np, "pd": pd, "Path": Path, "BSpline": BSpline,
        "display": lambda *args, **kwargs: None,
        "print": lambda *args, **kwargs: None,
        "find_peaks": find_peaks, "lombscargle": lombscargle,
        "weekly": data, "metadata": meta, "KEYS": KEYS,
        "features": meta.loc[meta.index.isin(study_index)].copy(),
        "location_series": dict(tuple(data.groupby(KEYS, sort=False))),
        "WEEKS_PER_YEAR": 52.0,
        "OUTPUT_FILE": output_dir / "features.csv",
    }
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code" or index in (2, len(notebook["cells"]) - 1):
            continue
        code = "".join(cell["source"])
        exec(compile(code, f"{notebook_path.name}:cell_{index}", "exec"), namespace)
    return namespace["feature_table"]

def run_both(root: str | Path | None = None):
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    outputs = {}
    for definition in ("january_december", "july_june"):
        folder = data_dir / "analysis_inputs" / definition
        weekly = pd.read_csv(folder / "standardized_weekly.csv", parse_dates=["date"])
        metadata = pd.read_csv(data_dir / "location_metadata.csv")
        outputs[definition] = calculate_features(weekly, metadata, definition, folder)
    return outputs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--year-definition", choices=["both", "january_december", "july_june"],
                        default="both")
    args = parser.parse_args()
    if args.year_definition == "both":
        run_both(args.root)
    else:
        root = args.root or Path(__file__).resolve().parent.parent
        data_dir = root / "data"
        folder = data_dir / "analysis_inputs" / args.year_definition
        weekly = pd.read_csv(folder / "standardized_weekly.csv", parse_dates=["date"])
        metadata = pd.read_csv(data_dir / "location_metadata.csv")
        calculate_features(weekly, metadata, args.year_definition, folder)
