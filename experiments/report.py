import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.paper_figures import resolution_figure
from experiments.plotting import read_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    results = ROOT / args.results_root
    figures = ROOT / args.figures
    figures.mkdir(parents=True, exist_ok=True)
    resolution = read_summary(results / "resolution" / "summary.csv")
    resolution_figure(resolution, figures)
    print(f"Generated {figures / 'resolution.pdf'}")


if __name__ == "__main__":
    main()
