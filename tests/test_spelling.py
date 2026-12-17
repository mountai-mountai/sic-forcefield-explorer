"""Reader-facing text uses American spelling."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = ["index.html", "README.md", "potentials.py", "force_field_report.json"]

# British spelling -> American spelling. Matched as whole words, any case.
BRITISH = {
    "centre": "center", "centres": "centers", "neighbour": "neighbor", "neighbours": "neighbors",
    "neighbouring": "neighboring", "colour": "color", "colours": "colors", "coloured": "colored",
    "behaviour": "behavior", "favour": "favor", "labelled": "labeled", "labelling": "labeling",
    "modelling": "modeling", "modelled": "modeled", "travelled": "traveled", "normalised": "normalized",
    "normalise": "normalize", "normalisation": "normalization", "localisation": "localization",
    "analyse": "analyze", "analysed": "analyzed", "optimise": "optimize", "optimised": "optimized",
    "minimise": "minimize", "maximise": "maximize", "summarise": "summarize", "recognise": "recognize",
    "organisation": "organization", "characterise": "characterize", "stabilise": "stabilize",
    "parametrise": "parametrize", "visualise": "visualize", "visualisation": "visualization",
    "grey": "gray", "metre": "meter", "metres": "meters", "fibre": "fiber", "artefact": "artifact",
    "artefacts": "artifacts", "defence": "defense", "licence": "license", "catalogue": "catalog",
    "programme": "program", "whilst": "while", "amongst": "among", "judgement": "judgment",
}
PATTERN = re.compile(r"\b(" + "|".join(sorted(BRITISH, key=len, reverse=True)) + r")\b", re.I)


@pytest.mark.parametrize("name", FILES)
def test_american_spelling(name):
    text = (ROOT / name).read_text()
    hits = sorted({m.group(0) for m in PATTERN.finditer(text)})
    assert not hits, f"{name}: " + ", ".join(f"{h} -> {BRITISH[h.lower()]}" for h in hits)
