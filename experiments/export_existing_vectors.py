import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.information import plot_information
from experiments.plotting import read_summary, style
from experiments.report import resolution_figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    style()
    rows = read_summary(args.results / "resolution" / "summary.csv")
    resolution_figure(rows, args.figures, formats=("pgf",))
    with (args.results / "information.csv").open(newline="") as handle:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(handle)]
    plot_information(rows, args.figures, formats=("pgf",))
    print("Exported resolution and information vectors from saved results.")


if __name__ == "__main__":
    main()
