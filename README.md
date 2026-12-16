# Si–C force-field explorer

An interactive walkthrough of a study that tests interaction laws for silicon atoms in graphene against 50 frames of electron-microscope (HAADF-STEM) video.

**Live page:** https://mountai-mountai.github.io/sic-forcefield-explorer/

**Main finding:** MACE-MP-0 puts the projected Si–C bond inside the measured interval (1.591 Å vs 1.601 Å). It gets the strain around Si wrong: the C–C bonds next to Si are compressed by 3.1% in the model but stretched by 2.8% in the frames.

This page is another way to view the results. The analysis itself (code, notes and validation table) lives in the main project, and every number on the page is read from its saved result files.

## What's on the page

| Section | What you can do |
|---|---|
| Frame viewer and tour | Play all 50 frames. Toggle detected atoms, bonds, Si site labels and Si tracks. Hover an atom for its neighbours and bond lengths. Zoom and pan. A six-step tour explains each layer. |
| Precision | Bond-length noise against frame gap, for supplied and image-only centres, with the image limit drawn in. Shows how the detector snaps centres to the pixel grid. |
| Interaction law | Morse fits and the underlying MACE scan points for Si–C and C–C, with Tersoff for comparison. Switch between energy U(r) and force F(r), and hover for values. |
| Projection | The buckled Si‑C₃ site from MACE, Tersoff and the Role B force field, with a slider from top view to side view and the 3D and projected bond lengths. |
| Noise model | Sliders for measurement noise and fixed disorder redraw the simulated Si–C length and C–Si–C angle histograms over the measured ones. |
| Scorecard | Data against MACE and Tersoff for six measurements, the strain in the three shells of C–C bonds around Si, and all 22 validation rows with method and source. |
| Environments | How removing Si near holes and in small rings narrows the angle spread, and projected Si–C length by site type. |
| Dynamics | Si stay, hop and longer-move shares by linking radius and by surroundings, plus the step-length histogram. |
| Stress test | 125 retuned versions of a small force field, showing that none makes the strain next to Si positive. Includes why its 1.655 Å bond isn't a measured value. |

## Reading the numbers

- **Distances are C–C-normalised.** Lengths are scaled so the median bulk C–C bond is 1.42 Å, which is also how the pixel size (0.157 Å/px) was set. So the data can't measure the C–C length itself.
- **Detected centres are time averages.** Each frame takes about 33 s, while bonds vibrate about 10¹³ times a second, so position scatter is measurement error plus fixed disorder. It doesn't give stiffness, which comes from the simulations instead.
- **The noise-model section is a simplified single-site version** of the full forward model (no thermal motion, no surrounding sheet). The official comparison numbers are the ones in the scorecard.
- **MACE's absolute stiffness runs soft.** Its graphene modulus is about 21% below experiment, so stiffness ratios are more reliable than absolute values in eV/Å².
- **Small groups are indicative only.** The edge-site rows (11 to 15 sites) are marked as such on the page.

## Run it locally

The page loads its data with `fetch`, so serve it over http rather than opening the file directly:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Then open http://127.0.0.1:8000. d3 (v7.8.5, from cdnjs) and the fonts (from Google Fonts) need an internet connection.

## Files

| Path | Contents |
|---|---|
| `index.html` | The whole page: layout, styles and chart code |
| `data.json` | Every plotted number, each block tagged with the result file it came from |
| `atoms.json` | Atom centres, species and site labels for all 50 frames, plus Si tracks and hop events |
| `frames/f00.jpg`–`f49.jpg` | The 50 STEM frames, contrast-stretched with one shared setting (512 × 512) |
| `build_data.py` | Builds the three data outputs from the main project's results |
| `sync_to_repo.sh` | Rebuilds the data and copies the page into this repo, then commits and pushes |

## Updating

`build_data.py` and `sync_to_repo.sh` only run inside the main project, because they read its result folders. In this repo they're kept for reference. To update the live page, run this from the main project:

```bash
./explorer/sync_to_repo.sh -m "Update explorer data"
```

The script rebuilds the data, copies the page here, commits only if something changed, and pushes. `--no-build` skips the rebuild and `--no-push` commits without pushing. GitHub Pages serves the `main` branch directly; `.nojekyll` makes it serve the files as they are.

## Data source

The STEM frames and the supplied atom coordinates come from Valleti, Ziatdinov & Kalinin, *Science Advances* (2021).
