# INTERFACE: navigation map

## Top level
| Path | Purpose |
|---|---|
| `README.md` | Overview, tool table, quick start, run the web app, CLI, Python API, inputs, validation summary |
| `CLAUDE.md` | Instructions for Claude (conventions, checks) |
| `ROADMAP.md`, `SESSION_LOG.md` | Plans (Done / Next / Ideas) and dated session entries |
| `run_web.py` | Starts the local web app on http://127.0.0.1:8271 |
| `app.sh`, `start.sh`, `stop.sh`, `Start.command`, `Stop.command` | Start/stop the web app in the background (`./app.sh start\|stop\|status\|restart [--port N] [--open]`; pid, port and log in `.run/`, git-ignored); first start creates `.venv` if needed; the `.command` files are the macOS double-click versions |
| `docs/usage_guide.md` | Inputs, key parameters, worked CLI / Python examples |
| `docs/methods.md` | Per tool: algorithm, assumptions, measured validation, references |
| `docs/img/` | Screenshots used by the README |
| `scripts/build_static.py` | Static demo site (`--out site`): every API response exported to JSON |
| `scripts/screenshots.py` | Playwright smoke test (`--static ROUTES`), `--shots` saves PNGs to docs/img |

## Package `smlmkit/`
| Module | Key contents |
|---|---|
| `registry.py` | `Param`, `Tool`, `register`, `get`, `all_tools`, `areas`, `LEVELS` |
| `results.py` | `Result` (`metric`, `image`, `table`, `plot`, `note`, `to_dict`, `save`); `_clean` (JSON-safe, accepts pandas) |
| `render.py` | colour maps, `to_png_data_url`, `label_colours`, `composite` |
| `io.py` | loaders by kind: image, stack, table, text, `locs` (nm), `tracks` (um), `traces`; `normalise` (header aliases + unit conversion), `load`, `load_path` |
| `core_psf.py` | `psf_model` (pixel-integrated Gaussian + Jacobian, optional astigmatic sx/sy), `fit_rois` (vectorised LM, `mle`/`lsq`, read-noise shift), `fisher_crlb`, `crlb_xy`, `thompson_sd`, `mortensen_lsq_sd`, `mortensen_mle_sd`, `sigma_from_optics` |
| `core_localize.py` | `detect_candidates` (DoG + MAD threshold), `extract_rois`, `localize_movie` (ADU -> locs table), `match_to_truth`, `robust_sd` |
| `core_astig.py` | `width_model`, `fit_calibration`, `z_from_widths`, `bead_stack`, `astig_spots`, `TRUE_X/Y` |
| `core_drift.py` | `xcorr_shift`, `rcc_drift`, `fiducial_drift`, `apply_drift`, `drift_error` |
| `core_render.py` | `extent`, `render_hist`, `render_gauss`, `frc_curve`, `smooth`, `threshold_crossing`, `split_halves`, `frc_resolution` |
| `core_link.py` | `_lap` (augmented Jaqaman LAP), `link_frames`, `close_gaps`, `link_tracks`, `link_scores`, `merge_blinks` |
| `core_cluster.py` | `dbscan_clusters`, `bounding_box`, `ripley`, `csr_envelope`, `pair_correlation`, `fit_pc_model`, `self_term_shape`, `fit_pc_measured` |
| `core_spt.py` | `track_arrays`, `msd_track`, `ensemble_msd`, `fit_msd_linear`, `fit_msd_anomalous`, `fit_msd_confined`, `jump_lengths`, `jump_pdf`, `fit_jumps`, `mss_slope` |
| `core_hmm.py` | `steps_by_track`, `fit_hmm` (batched Baum-Welch), `viterbi`, `dwell_times` |
| `core_bleach.py` | `chung_kennedy`, `find_steps` (Kalafut-Visscher SIC, optional guide), `levels`, `prune_steps`, `count_bleach_steps`, `analyse_traces`, `ztb_logpmf`, `fit_binomial` |
| `core_qpaint.py` | `events`, `dark_times`, `mean_dark_time` (mle / cdf), `qpaint_groups` |
| `core_sofi.py` | `sofi2_auto`, `sofi2_cross`, `fit_gaussian_width` |
| `synth.py` | `spot_rois`, `add_spot`, `camera`, `to_photons` |
| `synth_smlm.py` | `rings`, `filaments`, `clusters`, `drift_curve`, `blink_matrix`, `precision_nm`, `simulate_locs`, `simulate_movie` |
| `synth_spt.py` | `brownian`, `confined`, `directed`, `fbm`, `switching`, `detections` |
| `synth_count.py` | `bleach_traces`, `paint_clusters` |
| `workflows.py` | `WORKFLOWS` (6 multi-tool tasks with roles) |
| `glossary.py` | `GLOSSARY` (60+ terms) |
| `cli.py`, `__main__.py` | `python -m smlmkit list / help TOOL / run TOOL [FILE] -p k=v -o DIR` |

## Tools `smlmkit/tools/` (import order = page order)
| Module | Tools (level) | Helpers |
|---|---|---|
| `tirf.py` | `tirf_field` (routine) | `critical_angle`, `penetration_depth`, `interface_intensity` |
| `localisation.py` | `localize` (routine), `precision_bound` (advanced) | `CAMERA_PARAMS`, `precision_curves` |
| `astig.py` | `astig_3d` (advanced) | `calibrate_stack` |
| `postproc.py` | `drift_correct`, `merge_blinks`, `render` (routine) | `_filament_data` (cached demo), `true_bursts`, `LOCS_HELP` |
| `resolution.py` | `frc`, `sofi` (advanced) | |
| `clustering.py` | `dbscan`, `ripley` (routine), `pair_correlation` (advanced) | `_cluster_data`, `thomas_H` |
| `spt.py` | `link_tracks`, `msd`, `jump_distance` (routine) | `rgb_labels`, `DT`, `TRACKS_HELP` |
| `spt_states.py` | `diffusion_hmm`, `motion_class` (advanced) | `classify` |
| `counting.py` | `bleach_steps`, `subunit_count` (routine), `qpaint` (advanced) | `TRACES_HELP` |
| `common.py` | (no tools) | `unpack`, `need_cols`, `locs_image`, `to_px`, `hist_series`, `line`, `subsample`, `draw_tracks` |

## Web `smlmkit/web/`
| File | Contents |
|---|---|
| `app.py` | FastAPI: `/api/info`, `/api/tools`, `/api/demo/{id}` (cached), `POST /api/run/{id}`, glossary, workflows, docs; `STATIC_ENDPOINTS` |
| `static/core.js`, `style.css` | Shared kit (do not edit) |
| `static/style_app.css` | Project accents (magenta / yellow / cyan) and page styles |
| `static/main.js` | Lazy routes; registers `explorer.js` for `#/tirf-explorer` |
| `static/tools.js`, `result.js`, `plot.js` | Tool pages from the registry, result rendering, SVG plots |
| `static/home.js`, `workflows.js`, `docs.js` | Home, workflows, README / usage / methods / glossary / about |
| `static/explorer.js` | Interactive TIRF cross-section (angle, wavelength, n2 sliders); `tirf()` tested by `explorer.test.mjs` |
| `static/background.js` | Blinking-molecule background with fading localisation marks (off under reduced motion) |
| `static/icon.svg` | Coverslip, evanescent gradient and two glowing molecules |

## Tests `tests/`
| File | Checks |
|---|---|
| `test_registry.py` | Every tool documented, demo runs and is JSON-safe, workflows name real tools, CLI |
| `test_web.py` | API endpoints, run with params / errors, static build, assets, JS tests (node) |
| `test_io.py` | `locs` / `tracks` / `traces` loaders, header aliases, unit conversion, uploads through tools |
| `test_localisation.py` | MLE vs CRLB, LSQ vs Mortensen, movie localisation recall / precision, astigmatic z, TIRF formulas |
| `test_postproc.py` | RCC and fiducial drift, blink merging, rendering, FRC vs precision and drift, SOFI width ratio |
| `test_clustering.py` | CSR envelope, edge correction, Thomas-process H(r), g(r) = 1 for CSR, overcounting m, DBSCAN ARI |
| `test_spt.py` | Link precision / recall and gap closing, MSD D / sigma / alpha, jump populations, HMM, MSS + radius |
| `test_counting.py` | Step counting accuracy, no false steps, Chung-Kennedy edge, binomial n / p (robust), qPAINT |

## Data flow
movie (TIFF, ADU) -> `localize` -> locs table (frame, x, y nm, photons, precision) -> `merge_blinks` / `drift_correct`
-> `render`, `frc`, `dbscan`, `ripley`, `pair_correlation`, `qpaint`.
Detections (um) -> `link_tracks` -> tracks (track, frame, x, y um) -> `msd`, `jump_distance`, `diffusion_hmm`,
`motion_class`. Intensity traces -> `bleach_steps` -> per-trace counts -> `subunit_count`.
Each tool: loader (`io.py`) -> `Tool.execute` -> work functions (`core_*.py`) -> `Result` -> CLI folder / web JSON /
static site.
