# Methods and validation

For each tool: the algorithm, its assumptions, and how it was checked on synthetic data with known ground truth.
All numbers below were measured by running the tool demos and `tests/` (2026-11-27); they are properties of these
simulations, not guarantees for real data.

Conventions: localisation coordinates are in nm with the origin at the top-left corner of the first pixel (pixel
(row i, col j) has its centre at ((j + 0.5) a, (i + 0.5) a) for pixel size a). Tracks are in um and s.

## Synthetic data

- **Camera** (`synth.camera`): expected photons -> Poisson -> optional EMCCD gamma gain -> Gaussian read noise ->
  ADU = gain x electrons + offset. Demo default: sCMOS-like, gain 2 ADU/e-, offset 100, read noise 1.5 e-.
- **Spots** are pixel-integrated Gaussians (erf differences), the same model the fitter uses; real PSFs deviate from
  it, so precision on real data will be somewhat worse.
- **Blinking** (`synth_smlm.blink_matrix`): per-frame Markov chain off -> on (p_on), on -> off (p_off), on ->
  bleached (p_bleach). Photons per on-frame are gamma distributed.
- **Structures**: rings (radius 200 nm), worm-like filaments, Gaussian clusters plus a uniform background.
- **Drift**: smooth trend plus a gentle oscillation (~140 x 105 nm over 5000 frames).
- **Tracks** (`synth_spt`): Brownian, reflecting-disc confinement (20 sub-steps per frame), directed (drift velocity),
  fractional Brownian motion (exact Cholesky sampling), two-state switching; localisation noise added per point.
- **Counting** (`synth_count`): oligomers with n sites each labelled with probability p, exponential bleach times,
  invisible spots (no dye) excluded; DNA-PAINT docking sites with exponential dark and bright times.

## tirf_field

Critical angle asin(n2/n1); penetration depth `d = lambda / (4 pi) (n1^2 sin^2 theta - n2^2)^(-1/2)`; interface
intensities for s and p polarisation (Axelrod 1984); maximum angle asin(NA / n1). Validation: analytic; tests check
theta_c = 61.18 deg and d = 75.3 nm for 488 nm, 70 deg, 1.518 / 1.33, and that d decreases with angle. The JS TIRF
explorer page uses the same equations (checked by `explorer.test.mjs`).

## localize

1. ADU -> photons: (ADU - offset) / gain. 2. Difference-of-Gaussians filter (sigma, 3 sigma), local maxima above
`threshold` x 1.4826 MAD. 3. W x W windows (W = 2 ceil(3 sigma) + 1) fitted with `mu = b + N Ex Ey`, Ex the
integral of a Gaussian over each pixel. 4. Levenberg-Marquardt, vectorised over all spots: for MLE the gradient
`sum J (x / mu - 1)` and Fisher matrix `sum J J^T / mu` (sCMOS read noise as a variance shift: x + r^2, mu + r^2,
Huang et al. 2013); for LSQ `sum J (x - mu)` and `J J^T`. 5. CRLB from the inverse Fisher matrix at the solution.
Fits are rejected if the centre leaves the window or the width is outside 0.5-2.5 x the expected sigma.

Validation (demo, 400 frames, 10 rings, sparse blinking): recall 0.94, detection precision 1.00, robust SD of
(error / CRLB) = 1.11, fitted / true photons ~1.0. With 4x higher on-switching (denser frames) recall fell to 0.77
and ~10 % of localisations had errors > 50 nm from overlapping PSFs: the fitter is single-emitter.

## precision_bound

Spots at 10 photon levels (100-20 000), 300 per level, random sub-pixel position, 10 background photons/px, read
noise 1.5 e-, PSF 120 nm, pixel 100 nm. Compared with: numerical CRLB of the pixelated model (x, y, N, b, sigma all
free); Thompson et al. (2002); Mortensen et al. (2010) LSQ `var = sa^2/N (16/9 + 8 pi sa^2 b / (N a^2))` and MLE
`var = sa^2/N [1 + int_0^1 ln t / (1 + t / tau) dt]^-1`, `tau = 2 pi sa^2 b / (N a^2)`.

Validation: MLE / CRLB = 1.00 (>= 300 photons); LSQ / CRLB = 1.19; LSQ / Mortensen LSQ = 1.01. Tests (800 spots at
500 and 3000 photons): MLE within 0.9-1.12 x CRLB, LSQ within 0.9-1.1 x Mortensen, photons unbiased within 3 %;
Mortensen MLE agrees with the numeric CRLB within 8 %.

## astig_3d

Beads found in the maximum projection; each frame fitted with an elliptical Gaussian (sx, sy free) by MLE.
`sigma(z) = s0 sqrt(1 + u^2 + A u^3 + B u^4)`, `u = (z - c) / d` fitted per axis (Huang et al. 2008); z of a spot
minimises the squared distance between sqrt widths and the calibration curves on a 1 nm grid; matches at the edge
of the range are rejected.

Validation: synthetic stack (61 frames, 20 nm steps, 4 beads, foci at -250 / +250 nm): fitted foci -251 / +252 nm;
z read back from the stack 4.0 nm RMSE; 400 independent test spots (3000 photons, background 20) 14.8 nm RMSE over
+-500 nm (12.9-16.7 nm by depth quarter). Refractive-index mismatch is not corrected.

## drift_correct

RCC (Wang et al. 2014): n segments rendered at `px` and blurred by 1 px; FFT cross-correlation for all n(n-1)/2
pairs; peak refined by a log-parabola; least squares for segment drifts with iterative rejection of pairs with
residual > 30 nm; natural cubic spline to every frame. Fiducials: candidates where (3 x 300 nm)-neighbourhoods hold
>= min_fraction x n_frames localisations; per frame the brightest localisation within 300 nm of the previous
position; tracks whose median frame-to-frame jump exceeds 60 nm (sample regions, not beads) and duplicates are
discarded; mean of fiducial tracks, smoothed over 5 frames.

Validation (5000 frames of filaments, 48 640 localisations, drift ~140 x 105 nm): RCC 2.2 nm RMS error (offset
removed), fiducials (3 beads) 0.7 nm. Tests also check that drift correction improves FRC resolution by > 40 %.

## merge_blinks

Frame-by-frame LAP (`core_link.link_frames`) with memory = max_gap; groups -> photon-weighted mean position, summed
photons, precision `1 / sqrt(sum 1 / p_i^2)`.

Validation (filaments, max_dist 30 nm, gap 1): 25 413 merged events vs 25 305 true blink events (+0.4 %); 97.6 % of
merged groups contain one molecule only; median precision improves.

## render

Histogram: counts per pixel. Gaussian: localisations grouped into 8 precision quantile bins, each bin's histogram
blurred with the bin's median precision (minimum px / 2). Tests check that both conserve the number of
localisations (within 1 %).

## frc

Halves by random blocks of 50 frames (or random per localisation); histograms at `px`; sqrt-Hann window; FRC over
integer rings; moving average over 7 rings; first crossing of 1/7 (linear interpolation); mean curve of 3 random
splits (Nieuwenhuizen et al. 2013).

Validation: filaments at 1200 median photons (median precision 5.2 nm) give 18.2 nm (SD over splits 0.2 nm); the
same structure at 300 photons gives 36.4 nm. Tests: poorer precision gives > 1.5x worse FRC; resolution lies between
2 and 6 x the median precision for these dense filaments; uncorrected drift worsens FRC by > 1.6x. FRC is not a
direct ground-truth quantity, so only these relationships are tested.

## sofi

AC2 = `< dF(t) dF(t + lag) >` per pixel; XC2 places cross-cumulants of horizontal, vertical and diagonal neighbour
pairs on a 2x grid, divided by a distance factor estimated from the ratio of mean cross- to auto-cumulants over the
brightest 10 % of pixels (an empirical stand-in for the PSF-based factor of Dertinger et al. 2010).

Validation: 500 frames, filaments plus 3 isolated emitters far from them: Gaussian width 117.8 nm in the mean image
and 86.0 nm in AC2, ratio 0.73 (theory 0.707); XC2 ratio 0.74. Tests require 0.62-0.80.

## dbscan

scikit-learn DBSCAN; per cluster: n, centroid, radius of gyration, convex-hull area (scipy), density.

Validation (30 Gaussian clusters, SD 40 nm, ~15 molecules each, 300 background molecules, each blinking several
times; eps 50 nm, min_samples 12): ARI 0.79 against true membership, 30 / 30 true clusters have a found centre within
100 nm; 36 clusters found in total (some background molecules with many blinks form small clusters, the usual
overcounting artefact).

## ripley

K(r) from KD-tree pair distances with translation edge correction `w = A / ((W - |dx|)(H - |dy|))` (Ohser 1983),
L = sqrt(K / pi), H = L - r; pointwise 2.5-97.5 % envelope from n_sim uniform patterns.

Validation: the demo (one localisation per molecule, 8 nm error, cluster centres uniform over the window) is
compared with the expected curve given the realised cluster sizes,
`K = pi r^2 + A sum n_k(n_k - 1) / (n(n - 1)) (1 - exp(-r^2 / 4 s^2))`, s^2 = 40^2 + 8^2: max |dH| = 5.1 nm for peak
H = 275 nm (seed 1); over seeds 0-3 the max deviation was 5-18 nm, from chance placement of only 30 clusters. Tests:
CSR stays inside the envelope at > 85 % of radii with |H| < 15 nm; without edge correction H is biased below -15 nm.

## pair_correlation

g(r) from ring histograms with the same edge correction. Model `g = 1 + blinking term + A_p exp(-r / xi)`. Default
blinking term: shape built from the precision column (random pairs give per-axis variance p_i^2 + p_j^2), averaged
over each ring, amplitude m / density, so m (extra appearances per localisation) is fitted directly. Alternative:
`A_s exp(-r^2 / 4 sigma^2)` with free sigma (Sengupta et al. 2011; Veatch et al. 2012); there the clustering term is
not convolved with the PSF.

Validation (blinking clusters): m = 4.60 vs 4.96 computed from the molecule identities (7 % low); the single-Gaussian
option gives 3.66 (26 % low) because precisions vary between localisations. Tests require within 15 %.

## link_tracks

Step 1: per frame, augmented LAP (Jaqaman et al. 2008): cost = squared distance, forbidden beyond max_dist, "no link"
alternatives at 1.05 max_dist^2, solved with scipy's linear_sum_assignment. Step 2: gap closing between track ends
and starts 2..max_gap+1 frames later, cost d^2 / gap, gate max_dist sqrt(gap). No merging / splitting.

Validation (80 particles with D in {0.05, 0.2, 0.5} um^2/s, 50 ms frames, entering and leaving, 5 % missed
detections, 150 false positives): link precision 0.970, recall 0.972; tests check gap closing improves recall by
> 2 percentage points.

## msd

Time-averaged MSD per track (gaps handled), pair-weighted ensemble mean with SEM across tracks. Linear fit of the
first n_fit lags (weighted by pair counts): `MSD = 4 D t + c`, sigma^2 = (c + 4/3 D t_exp) / 4 (Michalet 2010).
Anomalous fit `4 D_alpha t^alpha + c` with relative weights.

Validation: D = 0.5, sigma = 30 nm, 80 x 100-point tracks: D = 0.475 (-5 %), sigma = 33 nm, alpha = 1.01. Tests: D
within 10 % and sigma within 25 % (100 tracks, different seed); fBm with alpha 0.6 recovered within 0.1.

## jump_distance

EM for a mixture of 2-D displacement densities `f_i r / (2 s_i) exp(-r^2 / 4 s_i)`, `s_i = D_i t + sigma^2`; BIC with
2k - 1 parameters.

Validation (60 tracks D = 0.05, 90 tracks D = 1.0, sigma 20 nm): BIC chooses 2; D = 0.051 and 1.00, fractions 0.400
/ 0.600 (true 0.4 / 0.6). Populations closer than ~3-fold in D were not tested and will be harder to separate.

## diffusion_hmm

Rayleigh emissions with per-axis variance v_k = 2 D_k dt + 2 sigma^2; Baum-Welch with scaled forward-backward,
vectorised over tracks (padded); Viterbi paths; BIC over 1-3 states. Tracks are split at missing frames.

Validation (60 tracks x 150 frames, D = 0.05 / 0.8, P_12 = 0.05, P_21 = 0.1): BIC selects 2 states; D = 0.049 /
0.802; P = [[0.953, 0.047], [0.100, 0.900]]; 96.8 % of steps assigned correctly. The 3-state fit splits the slow state
(0.042 / 0.069) with a worse BIC.

## motion_class

Moment scaling spectrum (Ewers et al. 2005): moments nu = 1..6 over lags 1..N/3, gamma_nu from log-log slopes,
S_MSS = slope of gamma_nu vs nu (including 0 at nu = 0). Classes: S < 0.3 confined, > 0.6 directed. Confined tracks:
`MSD = R^2 (1 - exp(-4 D t / R^2)) + c`.

Validation (40 free D = 0.3; 40 confined R = 0.2 um; 40 directed v = 2 um/s, D = 0.05; 100 points): accuracy 97.5 %;
median R = 0.199 um. In an earlier check with weaker directed motion (v = 1 um/s, D = 0.1), S_MSS of directed tracks
(5-95 %: 0.47-0.66) overlapped free ones (0.32-0.56), so weak transport is often called free.

## bleach_steps

Kalafut & Visscher (2008) greedy step finder with `SIC = penalty (k + 2) ln n + n ln(SSE / n)` on the raw trace
(penalty 2 by default); optional Chung-Kennedy guide (windows 4, 8, 16; M = 10; p = 20) for step positions; unit step
= median size of each usable trace's last step; pruning of steps < 0.5 unit; count = sum round(size / unit).

Validation (300 tetramers, p = 0.7, 500 frames, unit 100, noise SD 20, mean bleach time 100 frames): 98 % of traces
counted exactly; without unit-step refinement 89 %. Earlier development runs: penalty 1 (the published criterion)
over-counted 42 % of traces on raw data; running the SIC on the CK-filtered trace (whose noise is no longer
independent) over-segmented badly, which is why the SIC is evaluated on raw data. Tests: > 90 % exact on another seed,
< 0.2 false steps per flat noise trace.

## subunit_count

For n = 1..n_max: p (and miscount fraction eps when robust) by maximum likelihood of
`(1 - eps) ZTBinom(k; n, p) + eps / k_max`; best n = highest likelihood; profile-likelihood 95 % interval for p;
chi-square goodness of fit per n.

Validation: demo counts (from bleach_steps) give n = 4, p = 0.674 (95 % CI 0.650-0.700; true 0.7, slightly low
because dyes bleaching in the first frames are missed). On ideal binomial counts (3000 spots) n is exact and p within
0.03 for (4, 0.7), (3, 0.8), (2, 0.6). Robust mode keeps n = 4 when two spurious 6-7 step traces are added; the
non-robust fit jumps to n >= 7. Limitation: with p = 0.3 (n = 4, 300 traces) the fit gave n = 8, p = 0.14: at low p,
n is not identifiable from a step histogram.

## qpaint

DBSCAN grouping; events = runs of frames with gaps <= `gap`; dark times between events; tau_d = mean dark time
(maximum likelihood) or ECDF fit; n = tau_1 / tau_d (Jungmann et al. 2016).

Validation (72 groups, 1-6 sites, 40 000 frames, tau_1 = 2000 frames): 83 % exactly right after rounding, mean
relative error 12 % (ECDF fit: 72 % and 15 %). On 30 dark times the ECDF fit averaged 94 % of the true mean (SD 19 %)
vs 99 % (SD 17 %) for the sample mean. Precision is limited by the number of binding events per group.

## References

- Axelrod D. (1984) Annu Rev Biophys Bioeng 13:247-268.
- Banterle N. et al. (2013) J Struct Biol 183:363-367.
- Chung S.H., Kennedy R.A. (1991) J Neurosci Methods 40:71-86.
- Das R., Cairo C.W., Coombs D. (2009) PLoS Comput Biol 5:e1000556.
- Dertinger T. et al. (2009) PNAS 106:22287-22292; (2010) Opt Express 18:18875-18885.
- Ester M. et al. (1996) Proc KDD-96, 226-231.
- Ewers H. et al. (2005) PNAS 102:15110-15115.
- Huang B. et al. (2008) Science 319:810-813.
- Huang F. et al. (2013) Nat Methods 10:653-658.
- Jaqaman K. et al. (2008) Nat Methods 5:695-702.
- Jungmann R. et al. (2016) Nat Methods 13:439-442.
- Kalafut B., Visscher K. (2008) Comput Phys Commun 179:716-723.
- Kusumi A., Sako Y., Yamamoto M. (1993) Biophys J 65:2021-2040.
- Michalet X. (2010) Phys Rev E 82:041914.
- Mortensen K.I. et al. (2010) Nat Methods 7:377-381.
- Nieuwenhuizen R.P.J. et al. (2013) Nat Methods 10:557-562.
- Ober R.J., Ram S., Ward E.S. (2004) Biophys J 86:1185-1200.
- Ohser J. (1983) Math Operationsforsch Stat Ser Stat 14:63-71.
- Persson F. et al. (2013) Nat Methods 10:265-269.
- Qian H., Sheetz M.P., Elson E.L. (1991) Biophys J 60:910-921.
- Ripley B.D. (1977) J R Stat Soc B 39:172-212.
- Sengupta P. et al. (2011) Nat Methods 8:969-975.
- Smith C.S. et al. (2010) Nat Methods 7:373-375.
- Thompson R.E., Larson D.R., Webb W.W. (2002) Biophys J 82:2775-2783.
- Ulbrich M.H., Isacoff E.Y. (2007) Nat Methods 4:319-321.
- Veatch S.L. et al. (2012) PLoS One 7:e31457.
- Wang Y. et al. (2014) Opt Express 22:15982-15991.
