"""Worked workflows: which tools to chain for a common task, and why (shown on the Workflows page).

Each workflow: id, title, goal (one sentence), roles (job titles that do this work), steps [{tool, why}].
Every `tool` must be a registered tool id (checked by tests/test_registry.py).
"""
WORKFLOWS = [
    {"id": "smlm-pipeline", "title": "SMLM: from raw frames to a resolution estimate",
     "goal": "Turn a PALM / STORM / DNA-PAINT movie into a drift-corrected super-resolution image with a measured "
             "resolution.",
     "roles": ["Super-resolution imaging scientist", "Microscopy application scientist", "Image analysis scientist"],
     "steps": [
         {"tool": "precision_bound", "why": "Know the precision to expect from your photon counts and background "
                                            "before fitting, so you can tell whether the fit is efficient."},
         {"tool": "localize", "why": "Detect molecules in every frame and fit them by Poisson MLE; check that the "
                                     "error is close to the CRLB and the density is low enough."},
         {"tool": "merge_blinks", "why": "Join repeated localisations of one blink: fewer, more precise points."},
         {"tool": "drift_correct", "why": "Remove stage drift by redundant cross-correlation (or fiducials)."},
         {"tool": "render", "why": "Look at the result: Gaussian rendering at the measured precision."},
         {"tool": "frc", "why": "Report a resolution; repeat before and after drift correction to see its effect."},
     ]},
    {"id": "spt-diffusion", "title": "Single-particle tracking: diffusion analysis",
     "goal": "Measure diffusion coefficients, populations, binding states and confinement of membrane proteins.",
     "roles": ["Single-molecule biophysicist", "Image analysis scientist", "Microscopy application scientist"],
     "steps": [
         {"tool": "tirf_field", "why": "Know the excitation depth: TIRF restricts tracking to the basal membrane."},
         {"tool": "localize", "why": "Localise particles in every frame (convert nm to um for the tracking tools)."},
         {"tool": "link_tracks", "why": "Link detections into trajectories with gap closing for missed frames."},
         {"tool": "msd", "why": "Ensemble D, localisation error and anomalous exponent."},
         {"tool": "jump_distance", "why": "Separate mobile and immobile populations and their fractions."},
         {"tool": "diffusion_hmm", "why": "If populations exist, find the switching rates between them."},
         {"tool": "motion_class", "why": "Classify tracks as confined, free or directed; measure corral radii."},
     ]},
    {"id": "nanoscale-clustering", "title": "Nanoscale clustering of membrane proteins",
     "goal": "Decide whether a protein is clustered beyond what blinking alone produces, at what scale, and "
             "describe the clusters.",
     "roles": ["Super-resolution imaging scientist", "Image analysis scientist", "Cell biologist (quantitative "
                                                                              "imaging)"],
     "steps": [
         {"tool": "drift_correct", "why": "Drift smears clusters and creates false structure."},
         {"tool": "pair_correlation", "why": "Separate overcounting from blinking from genuine clustering."},
         {"tool": "merge_blinks", "why": "Reduce repeated localisations before cluster statistics."},
         {"tool": "ripley", "why": "Test against complete spatial randomness over a range of distances."},
         {"tool": "dbscan", "why": "Segment individual clusters: size, number of localisations, density."},
     ]},
    {"id": "subunit-counting", "title": "Counting subunits by photobleaching",
     "goal": "Determine the stoichiometry of an ion channel or receptor from single-spot bleaching steps.",
     "roles": ["Single-molecule biophysicist", "Ion-channel biophysicist", "Microscopy application scientist"],
     "steps": [
         {"tool": "tirf_field", "why": "Image in TIRF so each spot is a single complex in the membrane with low "
                                       "background."},
         {"tool": "bleach_steps", "why": "Count bleaching steps per spot with the step finder and unit-step "
                                         "refinement; inspect example traces."},
         {"tool": "subunit_count", "why": "Fit the step histogram with a zero-truncated binomial for n and p; "
                                          "compare neighbouring n."},
     ]},
    {"id": "qpaint-counting", "title": "DNA-PAINT: counting copies with qPAINT",
     "goal": "Count target molecules in unresolvable nanostructures from imager binding kinetics.",
     "roles": ["Super-resolution imaging scientist", "Single-molecule biophysicist", "DNA nanotechnology scientist"],
     "steps": [
         {"tool": "localize", "why": "Localise binding events over a long acquisition (tens of thousands of frames)."},
         {"tool": "drift_correct", "why": "Long DNA-PAINT runs drift; groups must stay together."},
         {"tool": "dbscan", "why": "Check the grouping radius on the structures."},
         {"tool": "qpaint", "why": "Dark-time analysis per group, calibrated with a single-site sample."},
     ]},
    {"id": "plan-3d", "title": "Planning a 3-D single-molecule experiment",
     "goal": "Choose illumination, photon budget and calibration for 3-D localisation.",
     "roles": ["Microscopy application scientist", "Imaging facility scientist", "Super-resolution imaging scientist"],
     "steps": [
         {"tool": "tirf_field", "why": "TIRF only reaches ~100-200 nm: for thicker 3-D work use HILO angles."},
         {"tool": "precision_bound", "why": "Photons needed for the lateral precision you want."},
         {"tool": "astig_3d", "why": "Calibrate the astigmatic PSF on beads and check the usable z range."},
         {"tool": "sofi", "why": "Alternative when the labelling is too dense for single-molecule fitting."},
     ]},
]
