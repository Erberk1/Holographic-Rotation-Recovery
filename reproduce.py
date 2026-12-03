import os

# Use one numerical thread for the reported timing comparisons.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-matplotlib")

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTRA_STUDIES = ("partial-visibility", "rotation-bound", "paired-headline", "branch-failures", "degree48-comparison")


def run(*arguments):
    print("Running " + " ".join(map(str, arguments)), flush=True)
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True)


def verify_mesh():
    mesh = ROOT / "data/bunny.ply"
    record = ROOT / "data/bunny_source.json"
    if not mesh.exists() or not record.exists():
        raise FileNotFoundError("Run python prepare_inputs.py first.")
    source = json.loads(record.read_text())
    if hashlib.sha256(mesh.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("The mesh differs from the recorded source.")
    return mesh


def verify_tex():
    directory = Path("/Library/TeX/texbin")
    if shutil.which("pdflatex") is None and (directory / "pdflatex").exists():
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ["PATH"]
    if shutil.which("pdflatex") is None:
        raise RuntimeError("Figure export requires pdflatex with the newtxtext and newtxmath packages.")


def render_results(output):
    results, figures = output / "results", output / "figures"
    run("experiments/plotting.py", "--results", results / "main", "--output", figures)
    run("experiments/plot_bandwidth.py", "--results-root", results, "--figures", figures)
    run("experiments/report.py", "--results-root", results, "--figures", figures)
    run("experiments/information.py", "--output-root", output)
    run("experiments/scaling.py", "report", "--output", results / "scaling", "--figures", figures)
    run("experiments/demonstration.py", "--results-root", results, "--figures", figures, "--data", ROOT / "data")
    run("experiments/export_existing_vectors.py", "--results", results, "--figures", figures)
    run("experiments/quadrupole_axis.py", "--output", figures / "quadrupole_axis.pdf")


def run_experiments(output, mesh):
    results, figures = output / "results", output / "figures"
    run("experiments/run_experiments.py", "--mesh", mesh, "--output", results / "main")
    run("experiments/run_experiments.py", "--dataset", "density", "--bandlimit", 4,
        "--label", "known-density-bandwidth-followup", "--output", results / "bandwidth_followup")
    run("experiments/run_experiments.py", "--dataset", "density", "--bandlimit", 4,
        "--sample-counts", 8000, 64000, "--grid-count", 25,
        "--label", "resolution-study", "--output", results / "resolution")
    run("experiments/scaling.py", "run", "--output", results / "scaling", "--figures", figures)
    render_results(output)


def run_additional_study(action, output, strict_inputs=False):
    results = output / "results"
    if action == "partial-visibility":
        run("-m", "experiments.partial_visibility", "--mesh", ROOT / "data/bunny.ply",
            "--output", results, "--figure", output / "figures/PartialVisibility.pdf")
    elif action == "rotation-bound":
        run("-m", "experiments.rotation_bound", "--output-root", output)
    elif action == "paired-headline":
        run("-m", "experiments.paired_headline", "run", "--output", results,
            "--inputs", output / "inputs")
    elif action == "branch-failures":
        run("-m", "experiments.branch_failures", "all", "--output", results)
    elif action == "degree48-comparison":
        flags = ["--strict-inputs"] if strict_inputs else []
        run("-m", "experiments.degree48_comparison", "--output", results, *flags)


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the numerical experiments in Estimating 3-D Rotation with Two Circular Correlations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Use Python 3.10 and requirements.txt for run, plot, partial-visibility and rotation-bound. "
               "The other actions use Python 3.12 and requirements-joint.txt. For the bunny, first run "
               "python prepare_inputs.py. For joint, add --comparators. Original figure exports require "
               "pdflatex, newtxtext and newtxmath. Individual studies write OUTPUT/results and, for "
               "figures, OUTPUT/figures. paired-headline also stores about 1.2 GB in OUTPUT/inputs.")
    parser.add_argument("action", choices=("run", "plot", "joint", "joint-resolution", "plot-joint") + EXTRA_STUDIES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="completed joint run for the doubled-grid comparison")
    parser.add_argument("--strict-inputs", action="store_true",
                        help="require the original input byte hash for degree48-comparison")
    args = parser.parse_args()
    if args.strict_inputs and args.action != "degree48-comparison":
        parser.error("--strict-inputs applies to degree48-comparison")
    output = args.output.resolve()
    if args.action in EXTRA_STUDIES:
        if args.action == "partial-visibility":
            verify_mesh()
        output.mkdir(parents=True, exist_ok=False)
        run_additional_study(args.action, output, args.strict_inputs)
        return
    if args.action in {"run", "joint", "joint-resolution"} and output.exists():
        raise FileExistsError("Choose a new output directory to preserve previous results.")
    if args.action in {"run", "plot"}:
        mesh = verify_mesh()
        verify_tex()
        if args.action == "run":
            run_experiments(output, mesh)
        else:
            render_results(output)
    elif args.action == "joint":
        run("experiments/joint_benchmark.py", "run", "--output", output)
        run("experiments/joint_benchmark.py", "check", "--output", output)
        run("experiments/joint_report.py", output, "--plot")
    elif args.action == "joint-resolution":
        if args.baseline is None:
            parser.error("joint-resolution requires --baseline pointing to a completed joint run")
        run("experiments/joint_resolution_check.py", "freeze", "--baseline", args.baseline.resolve(), "--output", output)
        run("experiments/joint_resolution_check.py", "run", "--output", output)
    else:
        run("experiments/joint_report.py", output, "--plot")


if __name__ == "__main__":
    main()
