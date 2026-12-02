import os
import shutil
from pathlib import Path

import matplotlib


def save_pgf(figure, destination, bbox_inches="tight"):
    if shutil.which("pdflatex") is None:
        tex_directory = Path("/Library/TeX/texbin")
        if (tex_directory / "pdflatex").exists():
            os.environ["PATH"] = str(tex_directory) + os.pathsep + os.environ["PATH"]
    if shutil.which("pdflatex") is None:
        raise RuntimeError("Exporting the editable vector figure requires pdflatex.")
    for artist in figure.findobj():
        if hasattr(artist, "set_rasterized"):
            artist.set_rasterized(False)
    settings = {
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}",
    }
    with matplotlib.rc_context(settings):
        figure.savefig(destination, backend="pgf", bbox_inches=bbox_inches)
    text = Path(destination).read_text()
    if "\\pgfimage" in text or "\\includegraphics" in text:
        raise ValueError("The figure contains an external image and is not self-contained.")
