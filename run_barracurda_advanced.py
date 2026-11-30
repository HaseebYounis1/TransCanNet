import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def apply_runtime_overrides(src: str, full: bool, tune: bool, reports_only: bool) -> str:
    replacements = {
        "RUN_BARRACURDA_FULL = False": f"RUN_BARRACURDA_FULL = {full}",
        "RUN_BARRACURDA_FULL = True": f"RUN_BARRACURDA_FULL = {full}",
        "RUN_BARRACURDA_TUNING = False": f"RUN_BARRACURDA_TUNING = {tune}",
        "RUN_BARRACURDA_TUNING = True": f"RUN_BARRACURDA_TUNING = {tune}",
        "RUN_BARRACURDA_REPORTS_ONLY = True": f"RUN_BARRACURDA_REPORTS_ONLY = {reports_only}",
        "RUN_BARRACURDA_REPORTS_ONLY = False": f"RUN_BARRACURDA_REPORTS_ONLY = {reports_only}",
    }
    for old, new in replacements.items():
        src = src.replace(old, new)
    return src


def run_direct(notebook: Path, full: bool = False, tune: bool = False, reports_only: bool = True):
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__", "__file__": str(notebook.resolve())}
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        print(f"[direct] executing cell {i:02d}")
        src = "".join(cell.get("source", []))
        if i == 3:
            src = apply_runtime_overrides(src, full=full, tune=tune, reports_only=reports_only)
        exec(compile(src, f"{notebook.name}:cell_{i}", "exec"), ns, ns)


def run_nbconvert(notebook: Path, output: Path, timeout: int):
    runtime_dir = Path("results") / "BarraCurda_Advanced" / "jupyter_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["JUPYTER_RUNTIME_DIR"] = str(runtime_dir.resolve())
    env["JUPYTER_DATA_DIR"] = str((runtime_dir / "data").resolve())
    env["JUPYTER_CONFIG_DIR"] = str((runtime_dir / "config").resolve())
    Path(env["JUPYTER_DATA_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["JUPYTER_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        str(notebook),
        "--output",
        output.name,
        "--output-dir",
        str(output.parent if output.parent != Path(".") else Path.cwd()),
        "--ExecutePreprocessor.timeout",
        str(timeout if timeout > 0 else -1),
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, env=env)


def main():
    parser = argparse.ArgumentParser(description="Run the BarraCurda TransCanNet advanced pipeline.")
    parser.add_argument("--notebook", default="TransCanNet_BarraCurda_Advanced.ipynb")
    parser.add_argument("--output", default="TransCanNet_BarraCurda_Advanced_executed.ipynb")
    parser.add_argument("--timeout", type=int, default=0)
    parser.add_argument("--engine", choices=["direct", "nbconvert"], default="direct")
    parser.add_argument("--full", action="store_true", help="Run full training on all BarraCurda CSV files.")
    parser.add_argument("--tune", action="store_true", help="Run the BarraCurda tuning pass before reporting.")
    parser.add_argument("--reports-only", action="store_true", help="Run metadata/reporting only.")
    args = parser.parse_args()

    notebook = Path(args.notebook)
    if not notebook.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook}")
    if args.engine == "direct":
        reports_only = args.reports_only or (not args.full and not args.tune)
        run_direct(notebook, full=args.full, tune=args.tune, reports_only=reports_only)
    else:
        run_nbconvert(notebook, Path(args.output), args.timeout)


if __name__ == "__main__":
    main()
