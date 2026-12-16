"""Build the data bundle for the interactive explorer (explorer/index.html).

Run:  /opt/anaconda3/envs/ffd-roleC/bin/python build_data.py   (from explorer/)

Reads saved results only (no relaxations, no refits). Writes:
  frames/fNN.jpg   50 contrast-stretched STEM frames (512 px, shared stretch)
  atoms.json       per-frame atom centres [row, col] (px ×10), species, A3 label code
  data.json        every number the page plots, each block tagged with its source file
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C = ROOT / "roleC_simulation"
A = ROOT / "roleA_geometry"
B = ROOT / "roleB_model"
sys.path.insert(0, str(C))

from forward import data_observables  # noqa: E402
from project import load_frames, pixel_scale  # noqa: E402

RC, RA, RB = C / "results", A / "results", B / "results"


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
    lab = pd.read_csv(RA / "a3_site_labels.csv", usecols=["frame", "atom", "species", "label", "coords"])
    lab = lab[lab.coords == "supplied"]
    codes = sorted(lab.label.dropna().unique())
    code = {k: i for i, k in enumerate(codes)}
    lab["code"] = lab.label.map(code).fillna(-1).astype(int)
    per = []
    for fi, f in enumerate(frames):
        l = lab[lab.frame == fi].set_index("atom").code.reindex(range(len(f))).fillna(-1).astype(int)
        per.append({"rc": (np.round(f[:, :2] * 10)).astype(int).ravel().tolist(),
                    "si": np.flatnonzero(f[:, 2] == 1).tolist(),
                    "lab": l.tolist()})
    tracks = pd.read_csv(RA / "a4_tracks.csv")
    tracks = tracks[tracks.radius_A == 2.5]
    ev = pd.read_csv(RA / "a4_events.csv")
    ev = ev[ev.radius_A == 2.5]
    return {"scale_A_per_px": scale, "labels": codes, "frames": per,
            "tracks": recs(tracks, ["frame", "track_id", "row", "col", "env", "label"], 2),
            "events": recs(ev, ["t", "u", "track_id", "disp_A", "event", "env_t"], 3)}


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


def build_data():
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
    D["hists"] = {"src": "roleC_simulation/forward.py data_observables() on the supplied centres",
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
    return D


if __name__ == "__main__":
    frames = load_frames()
    scale = float(pixel_scale(frames))
    build_frames()
    (HERE / "atoms.json").write_text(json.dumps(build_atoms(frames, scale), separators=(",", ":")))
    (HERE / "data.json").write_text(json.dumps(build_data(), separators=(",", ":"), ensure_ascii=False))
    print("scale", scale)
