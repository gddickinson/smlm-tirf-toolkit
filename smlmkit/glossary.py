"""Glossary shown on the Glossary page and used for tooltips on terms (keep entries one or two sentences)."""
GLOSSARY = {
    "TIRF": "Total internal reflection fluorescence: illumination beyond the critical angle creates an evanescent "
            "field that excites only ~100 nm next to the coverslip.",
    "Evanescent field": "The light field that leaks a short distance past a totally reflecting interface; its "
                        "intensity decays exponentially with depth.",
    "Penetration depth": "Depth d at which evanescent intensity falls to 1/e; d = lambda / (4 pi sqrt(n1^2 sin^2 "
                         "theta - n2^2)).",
    "Critical angle": "Angle of incidence asin(n2 / n1) above which light is totally reflected at an interface.",
    "HILO": "Highly inclined and laminated optical sheet: a steep beam just below the critical angle that excites a "
            "thin slab deeper in the cell than TIRF.",
    "Numerical aperture (NA)": "n sin(theta_max) of an objective; sets resolution, light collection and the largest "
                               "illumination angle.",
    "PSF": "Point spread function: the image of a single point emitter; approximated here by a Gaussian.",
    "SMLM": "Single-molecule localisation microscopy (PALM, STORM, DNA-PAINT): super-resolution from many frames of "
            "sparse, individually fitted molecules.",
    "PALM": "Photoactivated localisation microscopy: SMLM with photoactivatable or photoconvertible fluorescent "
            "proteins.",
    "STORM": "Stochastic optical reconstruction microscopy: SMLM with photoswitching organic dyes (dSTORM without an "
             "activator dye).",
    "DNA-PAINT": "Points accumulation for imaging in nanoscale topography with short dye-labelled DNA strands that "
                 "bind and unbind docking strands transiently.",
    "sptPALM": "Single-particle tracking PALM: tracking sparse photoactivated molecules to collect many short "
               "trajectories.",
    "Localisation": "The fitted position of one molecule in one frame, with its photons and precision.",
    "Localisation precision": "Standard deviation of repeated position estimates of the same molecule; ~ PSF width / "
                              "sqrt(photons).",
    "CRLB": "Cramer-Rao lower bound: the smallest variance any unbiased estimator can achieve, from the Fisher "
            "information of the noise model.",
    "Fisher information": "Expected curvature of the log-likelihood; its inverse bounds parameter variance (CRLB).",
    "MLE": "Maximum-likelihood estimation: parameters that make the observed data most probable under the noise model "
           "(Poisson for photon counts).",
    "Least squares (LSQ)": "Fitting by minimising squared residuals; not optimal for Poisson-noise images.",
    "Photon count": "Number of detected photons from a molecule in one frame; converted from camera counts with "
                    "(ADU - offset) / gain.",
    "ADU": "Analogue-to-digital unit: the camera's grey level.",
    "Camera gain": "ADU per photo-electron; needed to convert images to photons.",
    "Read noise": "Electronic noise added by the camera to each pixel read (sCMOS ~1-2 electrons RMS).",
    "EMCCD": "Electron-multiplying CCD camera; amplification adds an excess-noise factor of sqrt 2 (variance x 2).",
    "sCMOS": "Scientific CMOS camera: fast, low read noise, per-pixel offsets and gains.",
    "Astigmatism": "A cylindrical lens makes the PSF elliptical with an orientation that depends on z, encoding the "
                   "axial position.",
    "Drift": "Slow movement of the sample relative to the objective during acquisition.",
    "RCC": "Redundant cross-correlation: drift estimated from shifts between all pairs of time-segment images, solved "
           "by least squares.",
    "Fiducial": "A bright, stable marker (e.g. a gold bead) visible in every frame, used to measure drift.",
    "Blinking": "Repeated on/off switching of a fluorophore, giving several localisations of the same molecule.",
    "Overcounting": "Counting one molecule several times because it blinks.",
    "Rendering": "Drawing localisations as an image (histogram or Gaussians).",
    "FRC": "Fourier ring correlation: resolution measure from the correlation of two independent half-datasets in "
           "Fourier space; threshold 1/7.",
    "SOFI": "Super-resolution optical fluctuation imaging: cumulants of independent blinking narrow the PSF by sqrt(n) "
            "at order n.",
    "Cumulant": "Statistic of a time trace that keeps only correlated fluctuations; the 2nd-order cumulant is the "
                "(lagged) covariance.",
    "CSR": "Complete spatial randomness: points placed independently and uniformly (a Poisson process), the null "
           "model for clustering.",
    "Ripley's K": "Expected number of neighbours within distance r divided by density; pi r^2 under CSR. L = sqrt(K / "
                  "pi), H = L - r.",
    "Edge correction": "Weighting that compensates for neighbours outside the observation window.",
    "Pair-correlation function": "g(r): density of neighbours at distance r relative to the average; 1 for CSR.",
    "DBSCAN": "Density-based clustering: points with enough neighbours within eps form clusters; isolated points are "
              "noise.",
    "Radius of gyration": "RMS distance of a cluster's points from its centre.",
    "Adjusted Rand index": "Agreement between two clusterings, corrected for chance (1 identical, 0 random).",
    "qPAINT": "Counting DNA-PAINT binding sites from the mean dark time between binding events, n = tau_1 / tau_d.",
    "Dark time": "Time between two binding (or blinking) events of the same site or group.",
    "Track": "The sequence of positions of one particle over time.",
    "LAP": "Linear assignment problem: choosing the set of links with minimum total cost (solved by the Hungarian "
           "algorithm).",
    "Gap closing": "Joining track segments separated by frames where the particle was not detected.",
    "MSD": "Mean squared displacement as a function of time lag; 4 D t for free 2-D diffusion.",
    "Diffusion coefficient": "D: how fast a particle spreads; in 2-D the MSD grows as 4 D t (um^2/s).",
    "Anomalous exponent": "alpha in MSD ~ t^alpha: 1 free, < 1 sub-diffusive, > 1 super-diffusive or directed.",
    "Jump distance": "Displacement over a fixed lag; its distribution separates diffusing populations.",
    "HMM": "Hidden Markov model: observations generated by unobserved states that switch with fixed probabilities.",
    "Viterbi path": "Most likely sequence of hidden states given the observations and the model.",
    "BIC": "Bayesian information criterion, k ln n - 2 ln L: penalised likelihood used to choose model complexity.",
    "Moment scaling spectrum": "Slope of the scaling exponents of displacement moments vs moment order; 0.5 for free "
                               "diffusion (Ewers 2005).",
    "Confinement radius": "Radius of the region a confined particle explores; from the MSD plateau R^2.",
    "Photobleaching step": "An abrupt, permanent drop in spot intensity when one fluorophore bleaches.",
    "Chung-Kennedy filter": "Edge-preserving filter that averages forward and backward windows weighted by how well "
                            "each predicts the data.",
    "Step finder": "Algorithm that fits a piecewise-constant trace; here Kalafut-Visscher with an information "
                   "criterion.",
    "Stoichiometry": "Number of subunits of each kind in a protein complex.",
    "Labelling probability": "Chance that a subunit carries a detectable fluorophore (labelling, maturation, not "
                             "pre-bleached).",
    "Zero-truncated binomial": "Binomial distribution conditioned on at least one success: complexes without a dye "
                               "are invisible.",
    "Ground truth": "The known correct answer for synthetic data, used to measure how well a method works.",
    "MAD": "Median absolute deviation: a noise estimate that ignores outliers (x 1.4826 ~ standard deviation).",
}
