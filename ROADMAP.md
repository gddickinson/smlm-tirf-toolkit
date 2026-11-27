# Single-Molecule & Super-Resolution Toolkit: Roadmap

## Done
- [x] Tool registry, CLI, web app (tool pages with tooltips and help), static demo site, tests
- [x] 20 tools in 7 areas (TIRF physics, localisation, post-processing, resolution, clustering, SPT, counting):
      12 routine, 8 advanced, each with a synthetic demo that reports accuracy against ground truth
- [x] Input kinds `locs`, `tracks`, `traces` with header aliases and unit conversion
- [x] 6 workflows, 60+ glossary terms, interactive TIRF explorer page, blinking-molecule background, icon
- [x] Quantitative tests per area; README, usage guide, methods and validation docs

## Next
- [ ] Multi-emitter fitting for dense frames (localize currently fits one emitter per window)
- [ ] Experimental PSF (spline) fitting for 3-D, and refractive-index mismatch correction for astig_3d
- [ ] Per-pixel sCMOS offset / gain / variance maps in the MLE noise model
- [ ] Hansen et al. (2018) out-of-focus correction for jump-distance fractions
- [ ] Variational Bayes HMM (vbSPT-style) to choose the number of states without BIC
- [ ] Photobleaching: fit traces with blinking (upward steps) instead of discarding them; per-dataset false-step
      calibration from traces of known monomers
- [ ] FRC: Nieuwenhuizen correction for spurious correlations; FRC maps (local resolution)
- [ ] Ripley isotropic edge correction and arbitrary (cell-outline) windows

## Ideas
- [ ] SRRF-like radiality and higher-order / balanced SOFI
- [ ] Bayesian counting of subunits including pre-bleached and dark fractions from a reference sample
- [ ] Multi-colour SMLM: channel registration and coordinate-based colocalisation
- [ ] A live JS simulator of a blinking movie (density vs localisation success) next to the TIRF explorer
