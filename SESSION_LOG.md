# Session log

## 2026-11-27: start/stop scripts
- `Start.command` / `Stop.command`: double-click in Finder (macOS); tested through `open` (Terminal), first run built `.venv`.
- `./start.sh`, `./stop.sh` and `./app.sh start|stop|status|restart` (background server, `.run/` pid/port/log,
  first start creates `.venv` if no Python has the requirements). Checked: start, already-running, custom port,
  port held by another program (refuses, never stops it), stopping a server started outside the script, fresh `.venv`.

## 2026-11-27: project created
- Scaffolded from the shared analysis-toolkit template (registry -> CLI / web / static demo / tests).

## 2026-11-27: first full build (20 tools)
**Built.** Core method modules (`core_psf`, `core_localize`, `core_astig`, `core_drift`, `core_render`, `core_link`,
`core_cluster`, `core_spt`, `core_hmm`, `core_bleach`, `core_qpaint`, `core_sofi`), synthetic generators (`synth`,
`synth_smlm`, `synth_spt`, `synth_count`), 20 tools in 9 tool modules, input kinds `locs` / `tracks` / `traces`,
6 workflows, 60+ glossary terms, TIRF explorer page, blinking-molecule background and icon, docs. Removed the
template example tool. `results._clean` now accepts pandas Series.

**Decisions.**
- One vectorised Levenberg-Marquardt fitter for MLE and LSQ (and the astigmatic model), so thousands of spots fit
  in well under a second and the CRLB comes from the same Jacobian.
- Step finding: the published Kalafut-Visscher criterion over-counted 42 % of simulated traces; penalty 2 is the
  default, the SIC is always evaluated on raw data (running it on the Chung-Kennedy output over-segmented), and a
  unit-step refinement (prune < 0.5 unit, count round(size / unit)) raised exact counts from 89 % to 98 %.
- Binomial fit: zero-truncated, with an optional miscount fraction so a single spurious trace cannot force n up.
- qPAINT dark time by maximum likelihood (sample mean) by default: in simulation the CDF fit was ~6 % low and
  noisier; exact counts rose from 72 % to 83 %.
- Pair correlation: the blinking term's shape is built from the measured precisions (single-Gaussian fits
  underestimated overcounting by 26 %, now 7 %).
- Ripley validation against the expected curve for the realised cluster sizes; cluster centres uniform over the
  window (a margin made the pattern non-stationary).
- HMM forward-backward batched over tracks (7x faster, identical results).

**Measured validation (demos).** MLE / CRLB 1.00, LSQ / Mortensen 1.01; localisation recall 0.94, error / CRLB 1.11;
astigmatic z RMSE 14.8 nm; RCC drift error 2.2 nm, fiducials 0.7 nm; merge count error +0.4 %, purity 0.976;
FRC 18.2 nm vs 36.4 nm at 4x fewer photons; SOFI width ratio 0.73 (theory 0.707); DBSCAN ARI 0.79; Ripley max
deviation 5.1 nm; overcounting m 4.60 vs 4.96; link precision / recall 0.970 / 0.972; MSD D 0.475 (true 0.5), alpha
1.01; jump distance D 0.051 / 1.00, fractions 0.40 / 0.60; HMM D 0.049 / 0.802, 96.8 % states correct; motion
classes 97.5 %, R 0.199 um (true 0.2); step counts 98 % exact; binomial n = 4, p = 0.674 (true 0.7); qPAINT 83 %
exact. Known weak spots: dense blinking (recall 0.77), weak directed motion vs free, binomial n at low p (p = 0.3 gave
n = 8).

**Checks.** pytest (129 tests, ~30 s), ruff, static smoke test over every page and tool (no failures), screenshots
checked; all source files < 500 lines.

**Next.** See ROADMAP: multi-emitter fitting, sCMOS pixel maps, vbSPT-style HMM, FRC spurious-correlation correction.
