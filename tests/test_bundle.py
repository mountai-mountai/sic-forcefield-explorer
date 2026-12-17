"""The data bundle is complete and self-consistent, and the page only loads files that exist."""
import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def data():
    return json.loads((ROOT / "data.json").read_text())


@pytest.fixture(scope="module")
def atoms():
    return json.loads((ROOT / "atoms.json").read_text())


def test_fifty_frames_present(atoms):
    assert len(atoms["frames"]) == 50
    for i in range(50):
        f = ROOT / "frames" / f"f{i:02d}.jpg"
        assert f.exists() and f.stat().st_size > 10_000, f


def test_atom_arrays_line_up(atoms):
    n_labels = len(atoms["labels"])
    for f in atoms["frames"]:
        assert len(f["rc"]) % 2 == 0
        n = len(f["rc"]) // 2
        assert len(f["lab"]) == n and len(f["ring"]) == n
        assert all(0 <= i < n for i in f["si"])
        assert all(-1 <= c < n_labels for c in f["lab"])
        assert all(0 <= r < 32 for r in f["ring"])
        assert all(0 <= v <= 5120 for v in f["rc"])  # px × 10 on a 512 px frame


def test_events_point_at_known_tracks(atoms):
    tracks = {t["track_id"] for t in atoms["tracks"]}
    for e in atoms["events"]:
        assert e["track_id"] in tracks
        assert 0 <= e["t"] < e["u"] < 50


def test_calibration_is_honeycomb(data):
    c = data["calibration"]
    assert c["ratio"] == pytest.approx(math.sqrt(3), rel=0.02)
    assert c["scale_peak_A_per_px"] == pytest.approx(c["scale_used_A_per_px"], rel=0.01)
    assert c["field_of_view_nm"] == pytest.approx(8.03, abs=0.05)


def test_headline_numbers(data):
    """The figures quoted in the page text must match the data they come from."""
    mace = {r["bond"]: r for r in data["law"]["morse"] if r["method"] == "mace"}
    assert round(mace["SiC"]["r0"], 3) == 1.804
    assert round(mace["SiC"]["k_morse"], 1) == 17.5
    sic = next(r for r in data["step6M"]["rows"] if r["coords"] == "supplied"
               and r["model"] == "mace · noise + static" and r["observable"] == "SiC_3-fold")
    assert round(sic["model_median"], 3) == 1.591 and round(sic["data_median"], 3) == 1.601
    shell = {(r["model"], r["shell"]): r for r in data["shells"]["rows"] if r["coords"] == "supplied"}
    assert round(shell[("data", 1)]["strain_pct"], 1) == 2.8
    assert round(shell[("mace", 1)]["strain_pct"], 1) == -3.1


def test_validation_rows_complete(data):
    rows = data["validation"]["rows"]
    assert len(rows) >= 20
    for r in rows:
        assert r["cls"] in {"ok", "no", "mid"}
        assert all(r[k] for k in ("result", "method", "reference", "value", "verdict", "source"))


def test_references_have_dois(data):
    refs = data["references"]
    assert refs["dataset"]["doi"] == "10.1126/sciadv.abd5084"
    for r in refs["warner"]:
        assert re.fullmatch(r"10\.\d{4,}/\S+", r["doi"])
        assert "Warner" in r["authors"]


def test_page_loads_only_existing_files():
    html = (ROOT / "index.html").read_text()
    local = set(re.findall(r"(?:fetch|getJSON)\('([^']+)'", html))
    local |= set(re.findall(r'href="([^"#:]+\.(?:py|json))"', html))
    assert {"data.json", "atoms.json", "potentials.py", "force_field_report.json"} <= local
    for f in local:
        assert (ROOT / f).exists(), f
    assert "frames/f${String(i).padStart(2,'0')}.jpg" in html


def test_page_has_search_meta_and_title():
    html = (ROOT / "index.html").read_text()
    assert re.search(r"<title>[^<]+</title>", html)
    assert 'name="claude:search"' in html
