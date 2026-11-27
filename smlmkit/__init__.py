"""Single-Molecule & Super-Resolution Toolkit: TIRF, single-particle tracking and localisation microscopy.

Sub-pixel fitting, drift correction, rendering, FRC resolution, clustering, diffusion analysis, photobleaching step
counting and DNA-PAINT kinetics.

Subpackages and modules:
- registry.py      Param, Tool, register(), get(), all_tools(): the tool registry everything else reads
- results.py       Result (metrics, images, tables, plots, notes; save to a folder)
- render.py        arrays -> PNG data URLs (colour maps, label colours, composites)
- io.py            input loaders by kind (image, stack, table, text, locs, tracks, traces)
- core_psf.py      pixel-integrated Gaussian PSF, batch MLE / least-squares fitting, CRLB and precision formulas
- core_localize.py candidate detection, ROI extraction, movie -> localisation table, matching to truth
- core_astig.py    astigmatic width model, calibration, z lookup, synthetic bead stacks
- core_drift.py    RCC and fiducial drift correction
- core_render.py   histogram / Gaussian rendering, Fourier ring correlation
- core_link.py     LAP linking with gap closing, blink merging
- core_cluster.py  DBSCAN statistics, Ripley K/L/H, pair correlation and its blinking model
- core_spt.py      MSD, anomalous and confined fits, jump-distance mixtures, moment scaling spectrum
- core_hmm.py      hidden Markov model of diffusive states (Baum-Welch, Viterbi)
- core_bleach.py   Chung-Kennedy filter, step finder, zero-truncated binomial fits
- core_qpaint.py   DNA-PAINT binding events, dark times, qPAINT counts
- core_sofi.py     2nd-order SOFI auto- and cross-cumulants
- synth*.py        synthetic data with ground truth (camera, SMLM, SPT, counting)
- tools/           one module per group of tools; importing it registers them
- workflows.py     worked multi-tool workflows; glossary.py  terms
- cli.py           `python -m smlmkit list | help TOOL | run TOOL [FILE]`
- web/             FastAPI app + static front end (`python run_web.py`)
"""
__version__ = "0.1.0"
