"""Build the data bundle and exports for the interactive explorer (explorer/index.html).

Run:  /opt/anaconda3/envs/ffd-roleC/bin/python build_data.py   (from explorer/)

Reads saved results only (no relaxations, no refits). Writes:
  frames/fNN.jpg            50 contrast-stretched STEM frames (512 px, shared stretch)
  atoms.json                per-frame atom centers [row, col] (px ×10), species, site label,
                            ring-defect flags, Si tracks and step events
  data.json                 every number the page plots, each block tagged with its source file
  potentials.py             the interaction law as importable Python (Morse U(r), F(r), k)
  force_field_report.json   law, calibration, noise model, validation table and references
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C = ROOT / "roleC_simulation"
A = ROOT / "roleA_geometry"
B = ROOT / "roleB_model"
sys.path.insert(0, str(C))

from forward import data_observables  # noqa: E402
from project import R_CC, load_frames, pixel_scale  # noqa: E402

RC, RA, RB = C / "results", A / "results", B / "results"

# Ring-defect flags per atom (bitmask), from the A3 ring_sizes column.
RING_BITS = {"5": 1, "7": 2, "small": 4, "large": 8, "open": 16}

# Validation table shown on the page and exported in the report. Mirrors the table in
# SUBMISSION.md (section 2); verdict class: ok = holds, no = fails, mid = partial/reference.
VALIDATION = [
    ("Si–C Morse r₀", "constrained MACE scan", "DFT 1.762 Å (Susi et al.)", "1.804 Å (+2.4%)", "ok", "✓ (~3%)",
     "roleC_simulation/results/step4_morse.csv, step5_comparison.csv"),
    ("Si–C / C–C stiffness ratio", "Morse / Hessian", "Tersoff ratio about 0.54", "MACE 0.53 / 0.58", "ok", "✓",
     "roleC_simulation/results/step4_stiffness.csv"),
    ("Projected Si–C, noise-free", "MACE Si‑C₃ geometry", "DFT projected 1.557 Å", "1.590 Å (+2%)", "ok", "✓",
     "roleC_simulation/results/step3_projection.csv"),
    ("Graphene modulus", "MACE cell strain", "342 ± 50 N/m", "267 N/m (−21%)", "no", "✗ scale",
     "roleC_simulation/results/step5_comparison.csv"),
    ("Carbon noise, supplied centers", "same bond, frame gap 1", "image limit 0.139 Å", "0.049 [0.047, 0.051] Å",
     "mid", "reference (detector prior)", "roleA_geometry/results/a2_summary.csv"),
    ("Carbon noise, image-only refit", "same", "image limit 0.139 Å", "0.138 Å", "ok", "✓",
     "roleA_geometry/results/a1_image_information.csv, a2_summary.csv"),
    ("Bulk C–C spread", "MACE + measured noise and disorder", "STEM 0.089 Å", "0.084 Å", "ok", "✓",
     "roleC_simulation/results/step6_measured_comparison.csv"),
    ("Bulk C–C–C spread", "same", "STEM 6.27°", "5.40° (86%)", "ok", "✓", "same"),
    ("3-fold Si–C median", "same, supplied centers", "STEM 1.601 [1.584, 1.609]", "MACE 1.591 / Tersoff 1.556",
     "ok", "✓ MACE / ✗ Tersoff", "same"),
    ("Clean-site Si–C", "same vs site labels", "STEM 1.580 [1.569, 1.594]", "MACE 1.591", "ok", "✓",
     "roleC_simulation/results/step6_labels_comparison.csv"),
    ("C–Si–C spread, all 3-fold", "same", "STEM 21.5°", "MACE 10.4°", "no", "✗",
     "roleC_simulation/results/step6_measured_comparison.csv"),
    ("C–Si–C spread, clean sites", "same", "STEM 16.0° [12.6, 17.9]", "MACE 10.4°", "no", "✗ (5.6° left)",
     "roleC_simulation/results/step6_labels_gap.csv"),
    ("Armchair-pentagon Si–C", "site label, n = 15 (indicative)",
     "STEM 1.816 [1.777, 1.843]; Chen et al. 1.94 ± 0.10",
     "MACE 1.841 / Tersoff 1.794 with measured noise", "ok", "✓ both; doesn't discriminate",
     "roleC_simulation/results/step6_labels_comparison.csv"),
    ("Shell-1 C–C strain", "static projection", "STEM +2.78% [1.94, 3.39]", "MACE −3.14%", "no", "✗",
     "roleC_simulation/results/step6_measured_shells.csv"),
    ("Shell-1, image-only centers", "refit, fixed bond graph", "+0.86% [−0.74, 1.90]", "still ≠ −3%", "no", "✗",
     "roleA_geometry/results/a1_comparison.csv"),
    ("Max shell-1 under force-field retuning", "Role B, ±50% stiffness, ±0.1 Å r₀, Si–C in clean CI",
     "STEM +2.8%", "−2.15% (all 125 sets −3.6% to −1.3%)", "mid", "supports measurement, not law error",
     "roleB_model/results/falsification.csv"),
    ("Max C–Si–C spread under retuning", "same, measured noise", "clean STEM 16.0°", "11.2°", "no",
     "✗ constants can't explain", "same"),
    ("VFF 3D Si–C after matching STEM", "Role B VFF (under-buckles)", "DFT 1.762 / MACE 1.804", "1.655 Å", "no",
     "✗ degeneracy, not a STEM r₀", "roleB_model/NOTES.md"),
    ("Si–C median, image-only centers", "refit", "1.626 [1.613, 1.638] / clean 1.623 [1.607, 1.654]",
     "MACE 1.586", "no", "✗ estimator", "roleA_geometry/results/a1_comparison.csv"),
    ("Si hops are real", "step-length histogram", "peaks at 1.42 / 2.46 Å",
     "mild excess over a 0.5–1.1 Å continuum", "mid", "partial", "roleA_geometry/results/a4_events.csv"),
    ("Hop share near holes vs interior", "2.5 Å linking, block bootstrap", "difference ≠ 0",
     "22.8% vs 11.5%; +11 points [2.5, 21]", "ok", "✓", "roleA_geometry/results/a4_events.csv"),
    ("Hop share vs linking radius", "1.5 and 2.5 Å", "stable result", "11% vs 18% of matched steps", "no",
     "✗ radius-dependent", "roleA_geometry/results/a4_rates.csv"),
]
VCOLS = ("result", "method", "reference", "value", "cls", "verdict", "source")

# Warner-group papers used on the page. Metadata checked against Crossref (2026-12-17).
REFERENCES = [
    {"key": "chen2016", "authors": "Q. Chen, A. W. Robertson, K. He, C. Gong, E. Yoon, A. I. Kirkland, G.-D. Lee, J. H. Warner",
     "title": "Elongated Silicon–Carbon Bonds at Graphene Edges", "journal": "ACS Nano", "volume": "10",
     "pages": "142–149", "year": 2016, "doi": "10.1021/acsnano.5b06050",
     "use": "Measured Si–C bond length and C–Si–C angle at the armchair-pentagon edge (TEM at 800 °C), "
            "compared directly with the STEM edge sites and both potentials."},
    {"key": "robertson2014tetra", "authors": "A. W. Robertson, G.-D. Lee, K. He, E. Yoon, A. I. Kirkland, J. H. Warner",
     "title": "Stability and Dynamics of the Tetravacancy in Graphene", "journal": "Nano Letters", "volume": "14",
     "pages": "1634–1642", "year": 2014, "doi": "10.1021/nl500119p",
     "use": "Vacancy defects rebuild the lattice into non-hexagonal rings. The ring overlay flags these, and Si "
            "in 3- or 4-membered rings is left out of the clean-site set."},
    {"key": "robertson2014odd", "authors": "A. W. Robertson, G.-D. Lee, K. He, E. Yoon, A. I. Kirkland, J. H. Warner",
     "title": "The Role of the Bridging Atom in Stabilizing Odd Numbered Graphene Vacancies", "journal": "Nano Letters",
     "volume": "14", "pages": "3972–3980", "year": 2014, "doi": "10.1021/nl501320a",
     "use": "Same use: odd vacancies are another source of 5- and 7-membered rings around a site."},
    {"key": "robertson2015disl", "authors": "A. W. Robertson, G.-D. Lee, K. He, Y. Fan, C. S. Allen, S. Lee, H. Kim, "
                                         "E. Yoon, H. Zheng, A. I. Kirkland, J. H. Warner",
     "title": "Partial Dislocations in Graphene and Their Atomic Level Migration Dynamics", "journal": "Nano Letters",
     "volume": "15", "pages": "5950–5955", "year": 2015, "doi": "10.1021/acs.nanolett.5b02080",
     "use": "Atom-by-atom defect migration under the beam. The hop analysis reads Si steps between frames the same "
            "way, as beam-driven rather than thermal."},
    {"key": "robertson2015pores", "authors": "A. W. Robertson, G.-D. Lee, K. He, C. Gong, Q. Chen, E. Yoon, "
                                          "A. I. Kirkland, J. H. Warner",
     "title": "Atomic Structure of Graphene Subnanometer Pores", "journal": "ACS Nano", "volume": "9",
     "pages": "11599–11607", "year": 2015, "doi": "10.1021/acsnano.5b05700",
     "use": "Pore and hole edges. The ring overlay marks open faces, Si near holes is left out of the clean set, "
            "and Si near holes hops about twice as often as Si in clean lattice."},
    {"key": "warner2013", "authors": "J. H. Warner, G.-D. Lee, K. He, A. W. Robertson, E. Yoon, A. I. Kirkland",
     "title": "Bond Length and Charge Density Variations within Extended Arm Chair Defects in Graphene",
     "journal": "ACS Nano", "volume": "7", "pages": "9860–9866", "year": 2013, "doi": "10.1021/nn403517m",
     "use": "Related reading: measuring C–C bond-length variations near defects, the same quantity as the "
            "shell-strain test here."},
]
DATASET = {"authors": "S. V. Kalinin, O. Dyck, S. Jesse, M. Ziatdinov",
           "title": "Exploring order parameters and dynamic processes in disordered systems via variational autoencoders",
           "journal": "Science Advances", "volume": "7", "pages": "eabd5084", "year": 2021,
           "doi": "10.1126/sciadv.abd5084"}


def rnd(x, n=4):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, n) for v in x]
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), n)


def recs(df, cols=None, n=4):
    df = df[cols] if cols else df
    out = []
    for r in df.to_dict("records"):
        out.append({k: (rnd(v, n) if isinstance(v, (float, np.floating)) else
                        (None if pd.isna(v) else v)) for k, v in r.items()})
    return out


def hist(x, lo, hi, nb):
    h, e = np.histogram(np.asarray(x), bins=nb, range=(lo, hi))
    return {"lo": lo, "hi": hi, "counts": h.tolist(), "n": int(len(x))}


def ring_flags(s):
    if not isinstance(s, str):
        return 0
    f = 0
    for part in s.split(";"):
        if part == "open":
            f |= RING_BITS["open"]
        elif part.isdigit():
            n = int(part)
            f |= RING_BITS["5"] if n == 5 else RING_BITS["7"] if n == 7 else \
                RING_BITS["small"] if n < 5 else RING_BITS["large"] if n > 7 else 0
    return f


# ------------------------------------------------------------------ frames + atoms
def build_frames():
    stack = np.load(ROOT / "data" / "3DStack13-1-exp.npy")[..., 0]
    lo, hi = np.percentile(stack, [0.5, 99.7])
    out = HERE / "frames"
    out.mkdir(exist_ok=True)
    for i, img in enumerate(stack):
        v = np.clip((img - lo) / (hi - lo), 0, 1) ** 0.8
        Image.fromarray((v * 255).astype(np.uint8)).save(out / f"f{i:02d}.jpg", quality=82)


def build_atoms(frames, scale):
    lab = pd.read_csv(RA / "a3_site_labels.csv", usecols=["frame", "atom", "label", "ring_sizes", "coords"])
    lab = lab[lab.coords == "supplied"]
    codes = sorted(lab.label.dropna().unique())
    code = {k: i for i, k in enumerate(codes)}
    lab["code"] = lab.label.map(code).fillna(-1).astype(int)
    lab["ring"] = lab.ring_sizes.map(ring_flags)
    per = []
    for fi, f in enumerate(frames):
        l = lab[lab.frame == fi].set_index("atom").reindex(range(len(f)))
        per.append({"rc": (np.round(f[:, :2] * 10)).astype(int).ravel().tolist(),
                    "si": np.flatnonzero(f[:, 2] == 1).tolist(),
                    "lab": l.code.fillna(-1).astype(int).tolist(),
                    "ring": l.ring.fillna(0).astype(int).tolist()})
    tracks = pd.read_csv(RA / "a4_tracks.csv")
    tracks = tracks[tracks.radius_A == 2.5]
    ev = pd.read_csv(RA / "a4_events.csv")
    ev = ev[ev.radius_A == 2.5]
    return {"scale_A_per_px": scale, "labels": codes, "ring_bits": RING_BITS, "frames": per,
            "tracks": recs(tracks, ["frame", "track_id", "row", "col", "env", "label"], 2),
            "events": recs(ev, ["t", "u", "track_id", "disp_A", "event", "env_t"], 3)}


def calibration(frames, scale):
    """Second check on the pixel size: first- and second-neighbor C–C peaks (ratio should be √3)."""
    d = []
    for f in frames:
        c = f[f[:, 2] == 0, :2]
        p = np.array(sorted(cKDTree(c).query_pairs(19.0)))
        dd = np.linalg.norm(c[p[:, 0]] - c[p[:, 1]], axis=1)
        d.append(dd[dd >= 5])
    d = np.concatenate(d)
    edges = np.arange(5, 19.0001, 0.1)
    h, _ = np.histogram(d, edges)
    mid = (edges[:-1] + edges[1:]) / 2
    g = np.convolve(h / mid, [0.25, 0.5, 0.25], mode="same")

    def peak(lo, hi):
        m = (mid >= lo) & (mid <= hi)
        i = np.flatnonzero(m)[np.argmax(g[m])]
        y0, y1, y2 = g[i - 1], g[i], g[i + 1]
        return float(mid[i] + 0.1 * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2))

    p1, p2 = peak(6, 12), peak(13, 18)
    return {"src": "data/3DStack13-1-coord.npy (all C–C pairs, 5–19 px, 0.1 px bins, divided by r)",
            "mid_px": rnd(mid, 2), "g": rnd(g / g.max(), 4),
            "peak1_px": rnd(p1, 3), "peak2_px": rnd(p2, 3), "ratio": rnd(p2 / p1, 4), "sqrt3": rnd(np.sqrt(3), 4),
            "scale_peak_A_per_px": rnd(R_CC / p1, 5), "scale_used_A_per_px": rnd(scale, 5),
            "field_of_view_nm": rnd(512 * scale / 10, 3)}


# ------------------------------------------------------------------ summary data
def structure(method):
    from ase.io import read
    a = read(RC / "relaxed" / f"{method}_SiC3.extxyz")
    s = [i for i, x in enumerate(a.get_chemical_symbols()) if x == "Si"][0]
    d = a.get_distances(s, range(len(a)), mic=True, vector=True)
    r = np.linalg.norm(d, axis=1)
    keep = np.flatnonzero(r < 3.9)
    nb = np.argsort(r)[1:4]
    if method == "vff":
        p = read(RC / "relaxed" / "vff_pristine.extxyz")
        i, j, cc = __import__("ase.neighborlist", fromlist=["x"]).neighbor_list("ijd", p, 1.8)
        cc = float(np.mean(cc))
    else:
        st = pd.read_csv(RC / "step4_stiffness.csv")
        cc = float(st[(st.method == method) & (st.structure == "pristine") & (st.kind == "CC_3D")].value.iloc[0])
    proj = np.linalg.norm(d[nb, :2], axis=1).mean()
    return {"CC_bulk": rnd(cc, 4), "SiC_proj_norm": rnd(proj * 1.42 / cc, 4),
            "xyz": rnd(d[keep], 3), "si": int(np.flatnonzero(keep == s)[0]),
            "nbrs": [int(np.flatnonzero(keep == j)[0]) for j in nb],
            "SiC_3D": rnd(r[nb].mean(), 3),
            "SiC_proj": rnd(np.linalg.norm(d[nb, :2], axis=1).mean(), 3),
            "dz_nbrs": rnd(-d[nb, 2].mean(), 3)}


def edges_block(lit, labc):
    """Bulk vs edge Si–C: STEM site labels, both potentials (measured noise), Chen et al., DFT."""
    def litv(q):
        r = lit[lit.quantity == q].iloc[0]
        return {"value": rnd(r.reference), "type": r.reference_type, "source": r.source,
                "mace": rnd(r.mace), "tersoff": rnd(r.tersoff)}

    def lab(label):
        m = labc[(labc.data_label == label) & (labc.method == "mace")].iloc[0]
        t = labc[(labc.data_label == label) & (labc.method == "tersoff")].iloc[0]
        return {"n": int(m.n_si), "stem": rnd(m.data_SiC_A), "lo": rnd(m.data_SiC_A_lo), "hi": rnd(m.data_SiC_A_hi),
                "mace": rnd(m.model_SiC_A), "tersoff": rnd(t.model_SiC_A)}

    return {"src": "roleC_simulation/results/step6_labels_comparison.csv, step5_comparison.csv",
            "bulk": {**lab("far_no_short"), "dft_proj": litv("Si‑C₃ Si–C bond, projected (Å)")},
            "pentagon": {**lab("edge_armchair_pentagon"), "chen": litv("edge Si–C, armchair pentagon (Å)"),
                         "chen_angle": litv("edge C–Si–C angle, armchair pentagon (°)"), "chen_err": 0.10,
                         "chen_angle_err": 4, "chen_dft": 1.93, "chen_angle_dft": 92}}


def build_data(frames, scale):
    D = {}
    morse = pd.read_csv(RC / "step4_morse.csv")
    morse = morse[((morse.structure == "SiC3") & (morse.bond == "SiC")) |
                  ((morse.structure == "pristine") & (morse.bond == "CC"))]
    scans = pd.read_csv(RC / "step4_scans.csv")
    scans = scans[((scans.structure == "SiC3") & (scans.bond == "SiC")) |
                  ((scans.structure == "pristine") & (scans.bond == "CC"))]
    st = pd.read_csv(RC / "step4_stiffness.csv")
    st = st[st.structure.isin(["SiC3", "pristine"]) & st.kind.isin(["SiC_3D", "SiC_proj", "CC_3D"])]
    D["law"] = {"src": "roleC_simulation/results/step4_morse.csv, step4_scans.csv, step4_stiffness.csv",
                "morse": recs(morse, ["method", "bond", "r0", "a_per_A", "k_morse", "D_eV"]),
                "scans": recs(scans, ["method", "bond", "r", "E"]),
                "hessian": recs(st, ["method", "structure", "kind", "k_eff"])}
    lit = pd.read_csv(RC / "step5_comparison.csv")
    D["literature"] = {"src": "roleC_simulation/results/step5_comparison.csv",
                       "rows": recs(lit, ["quantity", "reference", "reference_type", "source",
                                          "mace", "mace_dev_pct", "tersoff", "tersoff_dev_pct"])}
    D["structures"] = {"src": "roleC_simulation/results/relaxed/*_SiC3.extxyz",
                       **{m: structure(m) for m in ("mace", "tersoff", "vff")}}
    D["calibration"] = calibration(frames, scale)

    info = pd.read_csv(RA / "a1_image_information.csv")
    lock = pd.read_csv(RA / "a1_pixel_locking.csv")
    lag = pd.read_csv(RA / "a2_noise_by_lag.csv")
    summ = pd.read_csv(RA / "a2_summary.csv")
    D["noise"] = {"src": "roleA_geometry/results/a1_image_information.csv, a1_pixel_locking.csv, "
                         "a2_noise_by_lag.csv, a2_summary.csv",
                  "image": recs(info), "locking": recs(lock, ["coords", "species", "frac_near_0_or_half",
                                                              "uniform_expectation"]),
                  "by_lag": recs(lag[lag.correction == "affine"],
                                 ["coords", "lag", "cls", "n_bonds", "obs_bond_std", "noise_bond_std",
                                  "static_bond_std", "noise_bond_std_lo", "noise_bond_std_hi"]),
                  "summary": recs(summ[(summ.correction == "affine") & (summ.lag == 1)],
                                  ["coords", "quantity", "value", "lo", "hi"])}
    inp = pd.read_csv(RC / "step6_measured_inputs.csv")
    D["obs_inputs"] = {"src": "roleC_simulation/results/step6_measured_inputs.csv", "rows": recs(inp)}

    obs, _ = data_observables()
    D["hists"] = {"src": "roleC_simulation/forward.py data_observables() on the supplied centers",
                  "SiC_3": hist(obs["SiC_3-fold"], 1.0, 2.3, 52),
                  "CSiC_3": hist(obs["CSiC_3-fold"], 60, 180, 60),
                  "CC_bulk": hist(obs["CC_bulk"], 1.0, 1.9, 60)}

    cmp6 = pd.read_csv(RC / "step6_measured_comparison.csv")
    D["step6M"] = {"src": "roleC_simulation/results/step6_measured_comparison.csv",
                   "rows": recs(cmp6, ["coords", "model", "observable", "data_median", "model_median",
                                       "data_robust_std", "model_robust_std"])}
    sh = pd.read_csv(RC / "step6_measured_shells.csv")
    sh["variant"] = sh.variant.fillna("")
    D["shells"] = {"src": "roleC_simulation/results/step6_measured_shells.csv",
                   "rows": recs(sh[(sh.model == "data") | (sh.variant == "noise + static")])}
    labc = pd.read_csv(RC / "step6_labels_comparison.csv")
    labc = labc[(labc.coords == "supplied")]
    D["labels"] = {"src": "roleC_simulation/results/step6_labels_comparison.csv, step6_labels_gap.csv",
                   "rows": recs(labc, ["method", "data_label", "n_si", "indicative", "data_SiC_A",
                                       "data_SiC_A_lo", "data_SiC_A_hi", "model_SiC_A",
                                       "data_CSiC_spread", "data_CSiC_spread_lo", "data_CSiC_spread_hi",
                                       "model_CSiC_spread", "data_shell1_pct", "data_shell1_pct_lo",
                                       "data_shell1_pct_hi"]),
                   "gap": recs(pd.read_csv(RC / "step6_labels_gap.csv"))}
    D["edges"] = edges_block(lit, labc)
    rates = pd.read_csv(RA / "a4_rates.csv")
    D["dynamics"] = {"src": "roleA_geometry/results/a4_rates.csv",
                     "rows": recs(rates[rates.event.isin(["stay", "hop_nn", "hop_2nd", "hop_any", "longer",
                                                          "appear", "disappear"])],
                                  ["radius_A", "env", "event", "n_events", "frac_of_matched", "per_frame"]),
                     "wander": recs(rates[rates.env == "wander"], ["radius_A", "quantity", "value"])}
    ev = pd.read_csv(RA / "a4_events.csv")
    ev = ev[(ev.radius_A == 2.5) & ev.event.isin(["stay", "hop_nn", "hop_2nd", "longer"])]
    D["disp_hist"] = {"src": "roleA_geometry/results/a4_events.csv (2.5 Å linking)",
                      **hist(ev.disp_A.clip(upper=5.99), 0, 6, 60)}
    D["roleB"] = {"src": "roleB_model/results/falsification_raw.csv, r0_degeneracy.csv, vff_validation.csv",
                  "fals": recs(pd.read_csv(RB / "falsification_raw.csv")),
                  "degen": recs(pd.read_csv(RB / "r0_degeneracy.csv")),
                  "validation": recs(pd.read_csv(RB / "vff_validation.csv"))}
    D["validation"] = {"src": "SUBMISSION.md, section 2", "rows": [dict(zip(VCOLS, r)) for r in VALIDATION]}
    D["references"] = {"dataset": DATASET, "warner": REFERENCES}
    return D


# ------------------------------------------------------------------ exports
POTENTIALS_PY = '''"""Si–C and C–C interaction law from the Si-doped graphene force-field study.

Generated by build_data.py from roleC_simulation/results/step4_morse.csv; do not edit by hand.
Source: MACE-MP-0 (medium) relaxed structures. One 3D bond is stretched or squeezed while the
rest of the cell relaxes, and a Morse curve is fitted over -0.15 to +0.30 Å about the minimum.

    U(r) = D_e * (1 - exp(-a (r - r0)))**2      (minimum set to zero)
    F(r) = -dU/dr                               (positive = repulsive)
    k    = U''(r0) = 2 a**2 D_e

Units: Å, eV, eV/Å, eV/Å². Trust r0 and k; D_e is a fit parameter over a short scan, not a
dissociation energy. MACE's absolute stiffness runs about 21% soft (graphene modulus 267 vs
342 N/m), so ratios of k are more reliable than absolute values.

Example:
    >>> from potentials import PARAMS, morse_force
    >>> round(morse_force(PARAMS["SiC"]["r0"] + 0.1, "SiC"), 2)
    -1.4
"""
import math

# MACE-MP-0 Morse parameters (the interaction law).
PARAMS = __PARAMS__

# Tersoff (1989) fits on the same structures, for comparison only.
TERSOFF = __TERSOFF__


def _p(bond, params=None):
    table = params or PARAMS
    if bond not in table:
        raise KeyError(f"unknown bond {bond!r}; choose from {sorted(table)}")
    return table[bond]


def morse_potential(r, bond="SiC", params=None):
    """Energy U(r) in eV relative to the minimum."""
    p = _p(bond, params)
    x = math.exp(-p["a"] * (r - p["r0"]))
    return p["De"] * (1 - x) ** 2


def morse_force(r, bond="SiC", params=None):
    """Radial force F(r) = -dU/dr in eV/Å (positive = repulsive)."""
    p = _p(bond, params)
    x = math.exp(-p["a"] * (r - p["r0"]))
    return -2 * p["a"] * p["De"] * x * (1 - x)


def stiffness(bond="SiC", params=None):
    """Curvature at the minimum, k = 2 a² D_e, in eV/Å²."""
    p = _p(bond, params)
    return 2 * p["a"] ** 2 * p["De"]


if __name__ == "__main__":
    for b in PARAMS:
        p = PARAMS[b]
        print(f"{b}: r0 = {p['r0']:.3f} Å, a = {p['a']:.3f} 1/Å, k = {stiffness(b):.2f} eV/Å², "
              f"F(r0 + 0.1) = {morse_force(p['r0'] + 0.1, b):.2f} eV/Å")
'''


def morse_params(morse, method):
    out = {}
    for _, r in morse[morse.method == method].iterrows():
        out[r.bond] = {"r0": round(float(r.r0), 5), "a": round(float(r.a_per_A), 5),
                       "De": round(float(r.D_eV), 5), "k": round(float(r.k_morse), 4),
                       "structure": r.structure}
    return out


def write_exports(D):
    morse = pd.read_csv(RC / "step4_morse.csv")
    morse = morse[((morse.structure == "SiC3") & (morse.bond == "SiC")) |
                  ((morse.structure == "pristine") & (morse.bond == "CC"))]
    mace, ters = morse_params(morse, "mace"), morse_params(morse, "tersoff")
    src = POTENTIALS_PY.replace("__PARAMS__", json.dumps(mace, indent=4)) \
                       .replace("__TERSOFF__", json.dumps(ters, indent=4))
    (HERE / "potentials.py").write_text(src)
    hk = {f"{r['method']}_{r['kind']}": r["k_eff"] for r in D["law"]["hessian"]}
    lit = {r["quantity"]: r for r in D["literature"]["rows"]}
    report = {
        "title": "Si–C force-field study of Si-doped graphene: exported results",
        "generated_by": "explorer/build_data.py from saved results (no recomputation)",
        "units": {"length": "Å", "energy": "eV", "force": "eV/Å", "stiffness": "eV/Å²"},
        "interaction_law": {
            "model": "MACE-MP-0 (medium), constrained bond scans, Morse fit",
            "form": "U(r) = De (1 - exp(-a (r - r0)))^2; F = -dU/dr; k = 2 a^2 De",
            "mace": mace, "tersoff_comparison": ters,
            "hessian_k_eV_per_A2": {"SiC_3D": hk.get("mace_SiC_3D"), "CC_3D": hk.get("mace_CC_3D"),
                                    "SiC_projected": hk.get("mace_SiC_proj")},
            "caveats": ["Absolute stiffness runs about 21% soft (graphene modulus 267 vs 342 ± 50 N/m).",
                        "De is a short-scan fit parameter, not a dissociation energy.",
                        "Center scatter in the STEM frames is measurement error plus fixed disorder, "
                        "so it does not give stiffness via equipartition."],
            "literature": {k: lit[k] for k in lit if "Si" in k or "C–C" in k}},
        "calibration": {k: v for k, v in D["calibration"].items() if k not in ("mid_px", "g")},
        "noise_model": {"supplied_centers": D["obs_inputs"]["rows"][0],
                        "per_axis_noise_A": {r["quantity"]: r["value"] for r in D["noise"]["summary"]
                                             if r["coords"] == "supplied"}},
        "validation": D["validation"]["rows"],
        "references": D["references"],
    }
    (HERE / "force_field_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    frames = load_frames()
    scale = float(pixel_scale(frames))
    build_frames()
    (HERE / "atoms.json").write_text(json.dumps(build_atoms(frames, scale), separators=(",", ":")))
    D = build_data(frames, scale)
    (HERE / "data.json").write_text(json.dumps(D, separators=(",", ":"), ensure_ascii=False))
    write_exports(D)
    print("scale", scale, "calibration ratio", D["calibration"]["ratio"])
