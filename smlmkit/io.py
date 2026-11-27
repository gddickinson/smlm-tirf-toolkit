"""Input loaders: bytes (an upload or a file) -> the data a tool's `run` expects, chosen by the tool's `input_kind`.

Kinds:  image  -> 2-D float array (first plane / channel of a TIFF, PNG or JPEG)
        stack  -> 3-D float array (t or z, y, x) from a multi-page TIFF
        volume -> same as stack (z, y, x); tools document the voxel size parameter they need
        table  -> pandas DataFrame from CSV / TSV
        text   -> str (FASTA, VCF, PDB, ... parsed by the tool itself)
        locs   -> DataFrame frame, x, y in nm (+ photons, precision, sigma when present); see `normalise`
        tracks -> DataFrame [track,] frame, x, y in um (no track column = unlinked detections)
        traces -> DataFrame, one column per intensity trace (rows = frames); long format trace, frame, intensity
                  is pivoted to wide
        none   -> no upload (the tool simulates or uses only parameters)
Projects add kinds here (one function each) and list them in KINDS.
"""
from __future__ import annotations

import io as _io
from pathlib import Path

import numpy as np

MAX_UPLOAD = 200 * 1024 * 1024


def _tiff(data: bytes) -> np.ndarray:
    import tifffile
    return tifffile.imread(_io.BytesIO(data)).astype(np.float32)


def _raster(data: bytes, name: str) -> np.ndarray:
    if name.lower().endswith((".tif", ".tiff")):
        return _tiff(data)
    from PIL import Image
    im = Image.open(_io.BytesIO(data))
    return np.asarray(im.convert("F") if im.mode not in ("I;16", "I") else im, dtype=np.float32)


def load_image(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    while a.ndim > 2:  # first plane; an RGB(A) last axis becomes its first channel
        a = a[..., 0] if a.shape[-1] in (3, 4) and a.ndim == 3 and a.shape[0] > 4 else a[0]
    return a


def load_stack(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    if a.ndim == 2:
        a = a[None]
    while a.ndim > 3:
        a = a[:, 0]
    return a


def load_table(data: bytes, name: str = ""):
    import pandas as pd
    sep = "\t" if name.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(_io.BytesIO(data), sep=sep)


def load_text(data: bytes, name: str = "") -> str:
    return data.decode("utf-8", errors="replace")


ALIASES = {
    "frame": ["frame", "frames", "t", "time_frame", "slice"],
    "x": ["x", "xnm", "x_nm", "position_x", "pos_x"],
    "y": ["y", "ynm", "y_nm", "position_y", "pos_y"],
    "photons": ["photons", "intensity", "photon", "n_photons", "nphotons", "amplitude"],
    "precision": ["precision", "uncertainty", "uncertainty_xy", "loc_precision", "sigma_loc", "lpx"],
    "sigma": ["sigma", "psf_sigma", "width"],
    "track": ["track", "track_id", "trackid", "trajectory", "traj", "particle", "id"],
    "bg": ["bg", "background", "offset"],
}
_SCALE = {"nm": 1.0, "um": 1000.0, "µm": 1000.0, "micron": 1000.0, "px": None, "pixel": None}


def normalise(df, length_unit: str = "nm"):
    """Rename common column spellings (case-insensitive, e.g. 'x [nm]', 'X', 'TRACK_ID', 'intensity [photon]') to
    frame, x, y, photons, precision, sigma, track, bg, and convert length columns to `length_unit` ("nm" or "um")
    when the header states a unit in brackets. Pixel units are left unchanged (the tool's pixel size applies)."""
    import re
    import pandas as pd
    out = {}
    for col in df.columns:
        m = re.match(r"^\s*([^\[\(]+?)\s*(?:[\[\(]\s*([^\]\)]*)\s*[\]\)])?\s*$", str(col))
        base = m.group(1).strip().lower().replace(" ", "_") if m else str(col).lower()
        unit = (m.group(2) or "").strip().lower() if m else ""
        for key, names in ALIASES.items():
            if base in names and key not in out:
                v = pd.to_numeric(df[col], errors="coerce")
                if key in ("x", "y", "precision", "sigma") and unit in _SCALE and _SCALE[unit]:
                    v = v * _SCALE[unit] / (1.0 if length_unit == "nm" else 1000.0)
                out[key] = v
                break
    res = pd.DataFrame(out)
    if "x" not in res or "y" not in res:
        raise ValueError(f"need x and y columns; found {list(df.columns)}")
    if "frame" not in res:
        res["frame"] = 0
    res = res.dropna(subset=["x", "y"]).reset_index(drop=True)
    res["frame"] = res["frame"].fillna(0).astype(int)
    return res


def load_locs(data: bytes, name: str = ""):
    return normalise(load_table(data, name), "nm")


def load_tracks(data: bytes, name: str = ""):
    return normalise(load_table(data, name), "um")


def load_traces(data: bytes, name: str = ""):
    import pandas as pd
    df = load_table(data, name)
    cols = {c.lower(): c for c in df.columns}
    if {"trace", "frame", "intensity"} <= set(cols):
        df = df.pivot_table(index=cols["frame"], columns=cols["trace"], values=cols["intensity"])
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    if df.shape[1] == 0 or df.shape[0] < 10:
        raise ValueError("need at least one numeric trace column with >= 10 frames")
    return df.interpolate(limit_direction="both")


KINDS = {"image": load_image, "stack": load_stack, "volume": load_stack, "table": load_table, "text": load_text,
         "locs": load_locs, "tracks": load_tracks, "traces": load_traces}


def load(kind: str, data: bytes, name: str = ""):
    if kind == "none":
        raise ValueError("this tool takes no input file")
    if kind not in KINDS:
        raise ValueError(f"no loader for input kind {kind!r}")
    if len(data) > MAX_UPLOAD:
        raise ValueError("file too large (limit 200 MB)")
    return KINDS[kind](data, name)


def load_path(kind: str, path: str | Path):
    p = Path(path)
    return load(kind, p.read_bytes(), p.name)
