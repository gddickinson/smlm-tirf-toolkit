# Usage guide

## Three ways to run a tool

1. **Web app**: `python run_web.py`, open http://127.0.0.1:8271, pick a tool, read its help, hover the **?** next to
   any parameter, upload a file (or keep the demo data) and press **Run**. Tables download as CSV.
2. **Command line**: `python -m smlmkit list`, `python -m smlmkit help TOOL`,
   `python -m smlmkit run TOOL my_file -p name=value -o results/`.
3. **Python**:
   ```python
   from smlmkit import registry, io
   data = io.load_path("locs", "my_localisations.csv")
   res = registry.get("dbscan").execute(data, {"eps": 40, "min_samples": 10})
   res.save("results/dbscan")      # result.json + PNGs + CSVs
   ```

Every tool without a file runs on its synthetic demo data and reports accuracy against the known answer, which is
the quickest way to learn what a parameter does: change it and watch the metrics.

## Input files

| kind | columns / content | notes |
|---|---|---|
| `stack` | multi-page TIFF (frames, rows, cols) | camera counts (ADU); set `pixel`, `gain` (ADU per electron) and `offset` |
| `locs` | `frame, x, y` in nm; optional `photons`, `precision` | header variants are recognised case-insensitively: `x [nm]`, `X`, `pos_x`, `intensity [photon]`, `uncertainty [nm]`, `sigma [nm]`; lengths labelled `[um]` are converted to nm; no frame column = all frame 0 |
| `tracks` | `track, frame, x, y` in um | `TRACK_ID`, `trajectory`, `particle` accepted for the track; `[nm]` headers are converted to um; without a track column the table is a list of detections (for `link_tracks`) |
| `traces` | one column per spot, one row per frame | or long format `trace, frame, intensity`; gaps are interpolated |
| `table` | `subunit_count`: a `dyes` or `steps` column | one count per spot (the `bleach_steps` per-trace table works) |

Coordinate origin: the top-left corner of the first pixel, so a pixel centre is at (index + 0.5) x pixel size.
Tools that read tracks need um because D comes out in um^2/s; divide nm by 1000 or label the header `x [nm]`.

## Parameters that matter most

- **localize**: `psf_sigma` (about 0.21 lambda / NA, larger with defocus), `gain` and `offset` (wrong values break
  the photon numbers and the MLE noise model), `threshold` (lower finds dimmer molecules and more false spots).
  Check the Error / CRLB metric on the demo to understand what a good fit looks like.
- **drift_correct**: `n_segments` (fewer for sparse data), `px` (2-3 x the precision).
- **merge_blinks**: `max_dist` ~3 x precision; `max_gap` 0-2 frames.
- **frc**: keep `split = blocks` unless blinks were merged; `px` well below the expected resolution.
- **dbscan**: `eps` near the cluster radius; `min_samples` above the number of localisations a single molecule
  produces (otherwise every molecule becomes a cluster).
- **ripley / pair_correlation**: crop to a region inside the cell first; the bounding box of the points is the window.
- **link_tracks**: `max_dist` 3-4 x the typical step sqrt(4 D dt) of the fastest particles, but below the distance
  between particles.
- **msd**: `dt` (frame interval), `n_fit` 2-4; set `t_exp` (exposure / dt) if you want the localisation error.
- **jump_distance / diffusion_hmm**: `sigma` = localisation error in um (from the msd tool or immobilised samples).
- **motion_class**: thresholds `low` / `high`; calibrate on simulations of your track length.
- **bleach_steps**: `penalty` (2 is a good default; higher = fewer steps); keep the unit-step refinement on.
- **subunit_count**: keep zero-truncation and robust mode on; compare the log-likelihood of neighbouring n.
- **qpaint**: `tau_1` must come from a single-site calibration at the same imager concentration.

## Worked example: SMLM movie to resolution (command line)

```bash
python -m smlmkit run localize movie.tif -p pixel=107 -p psf_sigma=130 -p gain=0.48 -p offset=100 -o out/loc
python -m smlmkit run merge_blinks out/loc/03_localisations_nm.csv -p max_dist=25 -o out/merge
python -m smlmkit run drift_correct out/merge/02_merged_localisations.csv -o out/drift
python -m smlmkit run frc out/merge/02_merged_localisations.csv -p px=5 -o out/frc_uncorrected
```

The numbered CSV names follow the order of blocks in each result (`result.json` lists them). The drift tool
reports the drift per frame; to analyse corrected coordinates in Python, apply it:

```python
from smlmkit import io, registry
from smlmkit.core_drift import rcc_drift, apply_drift
from smlmkit.core_render import frc_resolution

locs = io.load_path("locs", "out/merge/02_merged_localisations.csv")
drift, info = rcc_drift(locs, n_segments=10, px=30)
corrected = apply_drift(locs, drift)
print(frc_resolution(corrected, px=5)["resolution"], "nm")
```

## Worked example: tracking (Python)

```python
import pandas as pd
from smlmkit import io, registry

det = io.load_path("tracks", "detections_um.csv")            # frame, x, y in um
linked = registry.get("link_tracks").execute(det, {"max_dist": 0.6, "max_gap": 2})
tracks = pd.DataFrame(linked.blocks[-2]["rows"], columns=linked.blocks[-2]["columns"])  # the linked table
for tool, p in [("msd", {"dt": 0.03}), ("jump_distance", {"dt": 0.03, "sigma": 0.025}),
                ("diffusion_hmm", {"dt": 0.03, "sigma": 0.025})]:
    res = registry.get(tool).execute(tracks, p)
    print(tool, [(m["label"], m["value"]) for m in res.metrics])
```

Or use the work functions directly: `core_link.link_tracks`, `core_spt.ensemble_msd`, `core_spt.fit_jumps`,
`core_hmm.fit_hmm`.

## Worked example: subunit counting

```bash
python -m smlmkit run bleach_steps traces.csv -p penalty=2 -o out/steps        # check example traces in the PNGs
python -m smlmkit run subunit_count out/steps/04_per_trace_counts.csv -o out/binomial
```

`subunit_count` uses the `dyes` column when present (the unit-step quantised count, so two dyes bleaching in the
same frame count as two), otherwise `steps` (also `n_dyes`, `n_steps`, `counts`). Check the result against a sample of
known stoichiometry imaged the same way.
