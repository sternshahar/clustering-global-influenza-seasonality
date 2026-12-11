from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
CODES = ROOT / "codes"

NOTEBOOKS_BEFORE_SENSITIVITY = (
    "1_data_preparation.ipynb",
    "2_feature_calculation.ipynb",
    "3_main_clustering.ipynb",
    "4_climate_associations.ipynb",
    "5_sensitivity_16_features.ipynb",
    "6_sensitivity_year_shift.ipynb",
)


def _environment(temporary: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(temporary / "matplotlib"))
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    return env


def _run_notebook(name: str, env: dict[str, str]) -> None:
    notebook = CODES / name
    if not notebook.is_file():
        raise FileNotFoundError(f"Required notebook not found: {notebook}")
    program = """
import json, sys
from IPython.display import display
with open(sys.argv[1], encoding="utf-8") as stream:
    cells = json.load(stream)["cells"]
namespace = {"display": display, "__name__": "__main__"}
for i, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"{sys.argv[1]}:{i}", "exec"), namespace)
"""
    subprocess.run([sys.executable, "-B", "-c", program, str(notebook)],
                   cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def _run_script(name: str, env: dict[str, str]) -> None:
    script = CODES / name
    if not script.is_file():
        raise FileNotFoundError(f"Required script not found: {script}")
    subprocess.run([sys.executable, "-B", str(script)],
                   cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def main() -> None:
    with TemporaryDirectory(prefix="aim1_") as temp:
        env = _environment(Path(temp))
        for name in NOTEBOOKS_BEFORE_SENSITIVITY:
            _run_notebook(name, env)

        _run_script("downsampling.py", env)

        _run_notebook("8_results_figures.ipynb", env)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode if error.returncode > 0 else 1)
    except OSError:
        raise SystemExit(1)
