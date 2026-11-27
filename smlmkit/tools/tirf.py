"""TIRF physics: evanescent-field penetration depth, interface intensity and the critical angle (no input file)."""
from __future__ import annotations

import numpy as np

from ..registry import Param, Tool, register
from ..results import Result
from .common import line


def critical_angle(n1: float, n2: float) -> float:
    """Critical angle (degrees) for total internal reflection from medium n1 (glass) into n2 (sample); n1 > n2."""
    if n2 >= n1:
        raise ValueError("total internal reflection needs n1 > n2")
    return float(np.degrees(np.arcsin(n2 / n1)))


def penetration_depth(theta_deg, wavelength: float, n1: float, n2: float):
    """1/e intensity depth d = lambda / (4 pi) (n1^2 sin^2 theta - n2^2)^-1/2 (nm); NaN below the critical angle."""
    s = n1 ** 2 * np.sin(np.radians(np.asarray(theta_deg, float))) ** 2 - n2 ** 2
    return np.where(s > 0, wavelength / (4 * np.pi) / np.sqrt(np.where(s > 0, s, 1.0)), np.nan)


def interface_intensity(theta_deg, n1: float, n2: float):
    """Evanescent intensity at z = 0 relative to the incident beam for s- and p-polarisation (Axelrod 1984)."""
    t = np.radians(np.asarray(theta_deg, float))
    n = n2 / n1
    c2, s2 = np.cos(t) ** 2, np.sin(t) ** 2
    i_s = 4 * c2 / (1 - n ** 2)
    i_p = 4 * c2 * (2 * s2 - n ** 2) / (n ** 4 * c2 + s2 - n ** 2)
    return i_s, i_p


def _demo():
    return {}


def _run(data, wavelength, n1, n2, angle, na, z_max):
    tc = critical_angle(n1, n2)
    if na <= n2:
        theta_max = np.nan
    else:
        theta_max = float(np.degrees(np.arcsin(min(na / n1, 1.0))))
    d = float(penetration_depth(angle, wavelength, n1, n2))
    i_s, i_p = (float(v) for v in interface_intensity(angle, n1, n2)) if angle > tc else (np.nan, np.nan)
    res = Result(title="Evanescent field")
    res.metric("Critical angle", tc, "deg", "theta_c = asin(n2 / n1). Beyond it the beam is totally reflected.")
    res.metric("Max angle from NA", theta_max, "deg",
               "asin(NA / n1): the steepest angle the objective can deliver. TIRF needs NA > n2.")
    res.metric("Penetration depth", d, "nm", "Depth at which the intensity falls to 1/e (37 %) at the chosen angle.")
    res.metric("I(0), s-pol", i_s, "x incident", "Interface intensity relative to the incident beam (Axelrod 1984).")
    res.metric("I(0), p-pol", i_p, "x incident", "Same for p-polarised light (slightly higher just above theta_c).")
    hi = min(89.5, theta_max) if np.isfinite(theta_max) else 89.5
    th = np.linspace(tc + 0.05, 89.5, 300)
    dd = penetration_depth(th, wavelength, n1, n2)
    series = [line(th, dd, "penetration depth d")]
    if np.isfinite(theta_max):
        series.append({"name": "NA limit", "x": [theta_max, theta_max],
                       "y": [float(np.nanmin(dd)), float(np.nanmax(dd[th > tc + 1]))],
                       "kind": "line", "dash": True, "color": "var(--warn)"})
    series.append({"name": "chosen angle", "x": [angle], "y": [d], "kind": "scatter", "color": "var(--accent2)"})
    res.plot("Penetration depth vs incidence angle", series, "angle of incidence (deg)", "d (nm)", logy=True,
             caption="d diverges at the critical angle and approaches lambda / (4 pi sqrt(n1^2 - n2^2)) at 90 deg.")
    z = np.linspace(0, z_max, 200)
    curves = []
    for k, a in enumerate(sorted({round(angle, 1), round(tc + 1, 1), round((tc + hi) / 2, 1), round(hi, 1)})):
        if a <= tc:
            continue
        da = float(penetration_depth(a, wavelength, n1, n2))
        curves.append(line(z, np.exp(-z / da), f"{a:.1f} deg (d = {da:.0f} nm)", dash=a != round(angle, 1)))
    res.plot("Intensity vs distance from the coverslip", curves, "z (nm)", "I(z) / I(0)",
             caption="I(z) = I(0) exp(-z / d). Solid line: the chosen angle.")
    rows = [(a, float(penetration_depth(a, wavelength, n1, n2))) for a in np.arange(np.ceil(tc), 90, 1.0)]
    res.table("Penetration depth by angle", ["angle_deg", "depth_nm"], [(a, round(v, 1)) for a, v in rows])
    if np.isfinite(d):
        frac = 1 - np.exp(-100 / d)
        res.note(f"At {angle:g} deg the field decays with d = {d:.0f} nm, so {100 * frac:.0f} % of the excitation "
                 f"energy (integrated over depth) lies within 100 nm of the glass: only the basal membrane and "
                 f"structures next to it are excited, which is why TIRF backgrounds are so low.")
    else:
        res.note(f"{angle:g} deg is below the critical angle ({tc:.1f} deg): the beam is refracted into the sample "
                 "(epi or HILO illumination), not totally reflected.")
    if not np.isfinite(theta_max):
        res.note(f"NA {na} is not above n2 = {n2}: this objective cannot reach TIRF in this medium.")
    return res


register(Tool(
    id="tirf_field", title="TIRF evanescent field", area="TIRF physics", level="routine",
    summary="Penetration depth, interface intensity and critical angle of the evanescent field for your optics.",
    help="""**What it does.** Computes how deep total internal reflection fluorescence (TIRF) excitation reaches into
the sample for a given wavelength, refractive indices and angle of incidence, and whether your objective's numerical
aperture can reach that angle.

**When to use it.** Planning or reporting a TIRF experiment (methods sections ask for the penetration depth),
choosing between TIRF and HILO, or explaining why a structure 300 nm above the coverslip is invisible.

**How it works.** Beyond the critical angle theta_c = asin(n2 / n1) the light is totally reflected and an evanescent
wave decays into the sample as I(z) = I(0) exp(-z / d), with
`d = lambda / (4 pi) / sqrt(n1^2 sin^2 theta - n2^2)` (Axelrod 1984). The angle an objective can deliver is limited
by NA = n1 sin theta_max. Interface intensities for s and p polarisation follow Axelrod's Fresnel expressions.

**Pitfalls.** Real penetration depths are often larger than calculated: scattered light, the angular spread of the
beam and refractive-index variation inside cells (n2 is ~1.36-1.38 in cytoplasm, not 1.33) all add deeper
excitation. Angle calibration on the microscope is approximate; measure d with beads or a dye layer if it matters.

**On the demo data.** Defaults describe 488 nm excitation through a 1.49 NA oil objective (n1 = 1.518) into water:
theta_c = 61.2 deg and d = 75 nm at 70 deg.""",
    input_kind="none", run=_run, demo=_demo,
    input_help="No file: set the optical parameters.",
    params=[
        Param("wavelength", "Wavelength", "float", 488.0, "Excitation wavelength in vacuum.", 300, 1100, 1, unit="nm"),
        Param("n1", "Glass index n1", "float", 1.518, "Refractive index of the coverslip / immersion oil.",
              1.3, 2.0, 0.001),
        Param("n2", "Sample index n2", "float", 1.33,
              "Refractive index of the sample: water 1.33, cytoplasm ~1.36-1.38.", 1.0, 1.6, 0.001),
        Param("angle", "Angle of incidence", "float", 70.0, "Angle of the beam from the optical axis, in degrees.",
              0, 89.9, 0.1, unit="deg"),
        Param("na", "Objective NA", "float", 1.49, "Numerical aperture of the objective (TIRF needs NA > n2).",
              0.1, 1.7, 0.01),
        Param("z_max", "Depth range", "float", 500.0, "Largest distance from the glass shown in the intensity plot.",
              50, 5000, 10, unit="nm"),
    ],
    references=["Axelrod D. (1984) Total internal reflection fluorescence. Annu Rev Biophys Bioeng 13:247-268.",
                "Tokunaga M., Imamoto N., Sakata-Sogawa K. (2008) Highly inclined thin illumination enables clear "
                "single-molecule imaging in cells. Nat Methods 5:159-161."],
    tags=["TIRF", "evanescent", "HILO"],
))
