import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_direct(notebook: Path):
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    ns = {
        "__name__": "__main__",
        "__file__": str(notebook.resolve()),
    }
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        print(f"[direct] executing cell {i:02d}")
        exec(compile(src, f"{notebook.name}:cell_{i}", "exec"), ns, ns)


def main():
    parser = argparse.ArgumentParser(description="Execute the advanced TransCanNet notebook.")
    parser.add_argument("--notebook", default="TransCanNet_Pipeline_Advanced.ipynb")
    parser.add_argument("--output", default="TransCanNet_Pipeline_Advanced_executed.ipynb")
    parser.add_argument("--timeout", type=int, default=0, help="Notebook execution timeout in seconds; 0 means no timeout.")
    parser.add_argument(
        "--engine",
        choices=["direct", "nbconvert"],
        default="direct",
        help="Use direct Python execution for overnight runs, or nbconvert when Jupyter kernel permissions allow it.",
    )
    args = parser.parse_args()

    notebook = Path(args.notebook)
    if not notebook.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook}")

    if args.engine == "direct":
        run_direct(notebook)
        return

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
        str(Path(args.output).name),
        "--output-dir",
        str(Path(args.output).parent if Path(args.output).parent != Path(".") else Path.cwd()),
    ]
    if args.timeout > 0:
        cmd.extend(["--ExecutePreprocessor.timeout", str(args.timeout)])
    else:
        cmd.extend(["--ExecutePreprocessor.timeout", "-1"])

    runtime_dir = Path("results") / "TransCanNet_Advanced" / "jupyter_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["JUPYTER_RUNTIME_DIR"] = str(runtime_dir.resolve())
    env["JUPYTER_DATA_DIR"] = str((runtime_dir / "data").resolve())
    env["JUPYTER_CONFIG_DIR"] = str((runtime_dir / "config").resolve())
    Path(env["JUPYTER_DATA_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["JUPYTER_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

    print("Running:", " ".join(cmd))
    print("JUPYTER_RUNTIME_DIR:", env["JUPYTER_RUNTIME_DIR"])
    subprocess.check_call(cmd, env=env)


if __name__ == "__main__":
    main()
