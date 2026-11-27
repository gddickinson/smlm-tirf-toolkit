# Single-Molecule & Super-Resolution Toolkit

Python tools for TIRF microscopy, single-particle tracking (SPT) and single-molecule localisation microscopy
(PALM / STORM / DNA-PAINT): sub-pixel localisation with Cramer-Rao precision, astigmatic 3-D, drift correction,
rendering, Fourier ring correlation, SOFI, clustering statistics, linking and diffusion analysis, photobleaching step
counting with binomial stoichiometry, and qPAINT. Every tool has a demo on synthetic data with a known answer, reports
how close it gets to that answer, and runs the same way from a web page, the command line or Python.

![Home page](docs/img/home.png)

## Who it is for

Lab tasks: localising molecules in a STORM movie and checking the precision; correcting drift and reporting a
resolution; deciding whether a membrane protein is clustered beyond what blinking produces; measuring diffusion
coefficients, bound fractions and binding kinetics from sptPALM; counting the subunits of an ion channel by
photobleaching; counting DNA-PAINT docking sites; planning TIRF illumination.

Job roles: single-molecule biophysicist, super-resolution imaging scientist, microscopy application scientist,
image analysis scientist, imaging facility scientist.

## Tools

| id | area | level | what it does |
|---|---|---|---|
| `tirf_field` | TIRF physics | routine | Penetration depth, interface intensity, critical angle and NA limit of the evanescent field |
| `localize` | Localisation | routine | Detect molecules (DoG filter) and fit a pixel-integrated Gaussian by Poisson MLE or least squares, with per-localisation CRLB |
| `precision_bound` | Localisation | advanced | Measured precision vs photons for MLE and LSQ against the CRLB, Thompson and Mortensen formulas |
| `astig_3d` | Localisation | advanced | Calibrate astigmatic PSF widths vs z on a bead stack; z of single molecules from ellipticity |
| `drift_correct` | Post-processing | routine | Drift by redundant cross-correlation (RCC) or fiducial markers |
| `merge_blinks` | Post-processing | routine | Join localisations of one blink in consecutive frames |
| `render` | Post-processing | routine | Histogram or precision-weighted Gaussian rendering, full view and zoom |
| `frc` | Resolution | advanced | Fourier ring correlation resolution with block splitting (1/7 threshold) |
| `sofi` | Resolution | advanced | 2nd-order SOFI auto- and cross-cumulants on a blinking movie |
| `dbscan` | Clustering | routine | DBSCAN clusters with size, density and convex-hull statistics |
| `ripley` | Clustering | routine | Ripley's K, L, H with translation edge correction and a CSR envelope |
| `pair_correlation` | Clustering | advanced | g(r) separating repeated blinking from real clustering (Sengupta-type model) |
| `link_tracks` | Single-particle tracking | routine | Two-step LAP linking (Hungarian frame-to-frame + gap closing) |
| `msd` | Single-particle tracking | routine | MSD with D, localisation error (motion-blur aware) and anomalous exponent |
| `jump_distance` | Single-particle tracking | routine | Maximum-likelihood mixture of 1-3 diffusing populations, BIC |
| `diffusion_hmm` | Single-particle tracking | advanced | Hidden Markov model of diffusive states: D, switching rates, Viterbi paths |
| `motion_class` | Single-particle tracking | advanced | Moment scaling spectrum classification (confined / free / directed) and confinement radius |
| `bleach_steps` | Counting | routine | Kalafut-Visscher step finding with Chung-Kennedy filter and unit-step refinement |
| `subunit_count` | Counting | routine | Zero-truncated (robust) binomial fit of step counts: subunit number n and labelling probability p |
| `qpaint` | Counting | advanced | DNA-PAINT site counting from dark times between binding events |

12 routine and 8 advanced tools. There is also an interactive **TIRF explorer** page (angle, wavelength and sample
index sliders) showing which structures in a cell the evanescent field reaches.

![Localisation result](docs/img/result_localize.png)

## Quick start

```bash
git clone https://github.com/gddickinson/smlm-tirf-toolkit.git
cd smlm-tirf-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-web.txt
python -m smlmkit list                 # the tools, grouped by area
python -m smlmkit run localize         # run on the synthetic demo data
```

## Run the web app

```bash
./start.sh                    # starts http://127.0.0.1:8271 in the background and opens it
./stop.sh                     # stops it
./app.sh status               # also: ./app.sh start | stop | restart  [--port N] [--open]
```

On a Mac you can also double-click **Start.command** / **Stop.command** in Finder (they run the same
commands in a Terminal window). The first start uses `$PYTHON`, `./.venv` or `python3` if it has the packages in `requirements-web.txt`;
otherwise it creates `./.venv` and installs them (about a minute). The server runs in the background (log:
`.run/web.log`); `./stop.sh` also stops one the Project Hub started from this folder. In a terminal or on Windows:
`pip install -r requirements-web.txt` then `python run_web.py` (Ctrl-C stops it).

Pick a tool, read its help, hover the **?** next to any parameter for what it does, upload a file (or keep the demo
data) and press **Run**. Tables download as CSV. Nothing leaves your computer.

## Command line

```bash
python -m smlmkit help msd                                    # help, parameters with ranges, references
python -m smlmkit run localize movie.tif -p pixel=107 -p gain=0.5 -p offset=100 -o results/locs
python -m smlmkit run drift_correct results/locs/03_localisations_nm.csv -o results/drift
python -m smlmkit run msd tracks.csv -p dt=0.03 -p n_fit=4
```

Each run writes `result.json`, one PNG per image and one CSV per table to the output folder.

## Python API

```python
from smlmkit import io, registry
from smlmkit.core_psf import fit_rois, crlb_xy           # the work functions are importable on their own

locs = io.load_path("locs", "localisations.csv")         # frame, x, y in nm (common header spellings accepted)
res = registry.get("frc").execute(locs, {"px": 5})
print(res.metrics)
res.save("results/frc")
```

## Static demo site

`python scripts/build_static.py --out site` exports every page and every tool's demo result (computed by the
Python code through the real API) as a static site (about 1.3 MB). It shows results for default parameters only;
uploads need the local app.

## Input formats

| kind | used by | format |
|---|---|---|
| `stack` | localize, astig_3d, sofi | multi-page TIFF, camera counts (ADU); set pixel size, gain, offset |
| `locs` | drift_correct, merge_blinks, render, frc, dbscan, ripley, pair_correlation, qpaint | CSV with frame, x, y in nm; optional photons, precision. Headers like `x [nm]`, `X`, `intensity [photon]`, `uncertainty [nm]` are recognised; `[um]` is converted |
| `tracks` | link_tracks (detections), msd, jump_distance, diffusion_hmm, motion_class | CSV with track, frame, x, y in um (`[nm]` headers converted); link_tracks needs no track column |
| `traces` | bleach_steps | CSV, one column per spot, one row per frame; or long format trace, frame, intensity |
| `table` | subunit_count | CSV with a `dyes` or `steps` column (one count per spot) |
| `none` | tirf_field, precision_bound | parameters only |

## Validation summary

Measured by running each tool's demo (and the tests) on synthetic data with known ground truth. See
[docs/methods.md](docs/methods.md) for details and conditions where methods do worse.

| tool | test | result |
|---|---|---|
| precision_bound | MLE precision / CRLB (>= 300 photons) | 1.00 |
| precision_bound | LSQ precision / Mortensen LSQ formula | 1.01 (LSQ / CRLB 1.19) |
| localize | recall; error / CRLB (sparse blinking rings) | 0.94; 1.11 |
| astig_3d | z RMSE of test spots, 3000 photons, +-500 nm | 14.8 nm |
| drift_correct | RCC / fiducial error vs a ~140 x 105 nm drift | 2.2 nm / 0.7 nm RMS |
| merge_blinks | merged events vs true blinks; purity | +0.4 %; 0.976 |
| frc | resolution at 1200 vs 300 median photons | 18.2 vs 36.4 nm |
| sofi | PSF width ratio AC2 / mean image (theory 0.707) | 0.73 |
| dbscan | adjusted Rand index; true clusters recovered | 0.79; 30 / 30 |
| ripley | max deviation of H(r) from the analytic Thomas curve | 5.1 nm (peak H 275 nm) |
| pair_correlation | repeat appearances m, estimated vs true | 4.60 vs 4.96 |
| link_tracks | link precision / recall (5 % missed, 150 false detections) | 0.970 / 0.972 |
| msd | D for true 0.5 um^2/s; alpha | 0.475; 1.01 |
| jump_distance | D and fractions for (0.05, 1.0) at 40 / 60 % | 0.051, 1.00 at 40.0 / 60.0 % |
| diffusion_hmm | D for (0.05, 0.8); steps in the right state | 0.049, 0.802; 96.8 % |
| motion_class | classification accuracy; confinement radius (true 0.2 um) | 97.5 %; 0.199 um |
| bleach_steps | traces counted exactly (tetramers, p = 0.7) | 98 % |
| subunit_count | n; p (true 4; 0.7) | 4; 0.674 (CI 0.650-0.700) |
| qpaint | groups exactly right after rounding (1-6 sites) | 83 % |
| tirf_field | d at 70 deg, 488 nm, n 1.518 / 1.33 | 75.3 nm (analytic) |

![Photobleaching steps](docs/img/result_bleach_steps.png)

## Testing

```bash
python -m pytest -q                    # 129 tests, about 30 s
python -m ruff check .
python scripts/screenshots.py --static "" tools workflows glossary tirf-explorer tool/localize   # browser smoke test
```

The tests check every tool's documentation and demo (contract tests), the web API and static build, the input
loaders, and quantitative accuracy against ground truth for each area (`tests/test_<area>.py`).

## Project layout

```
smlmkit/            package: core_*.py (methods), synth*.py (synthetic data), tools/ (registered tools),
                    io.py, results.py, render.py, registry.py, workflows.py, glossary.py, cli.py
smlmkit/web/        FastAPI app and the static front end (plain ES modules)
scripts/            build_static.py, screenshots.py
tests/              contract, web, io and per-area accuracy tests
docs/               usage_guide.md, methods.md, img/
```

See [INTERFACE.md](INTERFACE.md) for the full map.

## Credits

Built by George Dickinson with Claude Code (Anthropic).

Methods: Gaussian MLE localisation after Smith et al. (2010); precision theory of Thompson et al. (2002), Mortensen
et al. (2010) and Ober et al. (2004); sCMOS noise handling after Huang et al. (2013); astigmatic 3-D after Huang et
al. (2008); RCC drift correction after Wang et al. (2014); FRC after Nieuwenhuizen et al. (2013) and Banterle et al.
(2013); SOFI after Dertinger et al. (2009, 2010); DBSCAN (Ester et al. 1996); Ripley (1977) with Ohser (1983) edge
correction; pair correlation after Sengupta et al. (2011); LAP tracking after Jaqaman et al. (2008); MSD analysis after
Qian et al. (1991) and Michalet (2010); HMM of diffusive states after Das et al. (2009) and Persson et al. (2013);
moment scaling spectrum after Ewers et al. (2005); step finding after Kalafut & Visscher (2008) and Chung & Kennedy
(1991); subunit counting after Ulbrich & Isacoff (2007); qPAINT after Jungmann et al. (2016); TIRF optics after
Axelrod (1984). Full references are on each tool page and in docs/methods.md. All data in the repository are
synthetic.

## Licence

MIT (see LICENSE).
