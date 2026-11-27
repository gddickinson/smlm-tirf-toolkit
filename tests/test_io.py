"""Input loaders for localisation, track and trace files."""
import numpy as np
import pytest

from smlmkit import io, registry


def test_locs_loader_recognises_headers():
    df = io.load("locs", b"id,frame,x [nm],y [nm],intensity [photon],uncertainty [nm]\n1,3,100,200,500,10\n", "a.csv")
    assert list(df[["frame", "x", "y", "photons", "precision"]].iloc[0]) == [3, 100, 200, 500, 10]


def test_locs_loader_converts_um_and_defaults_frame():
    df = io.load("locs", b"X [um],Y [um]\n0.1,0.2\n", "a.csv")
    assert df["x"].iloc[0] == pytest.approx(100) and df["frame"].iloc[0] == 0


def test_tracks_loader_converts_nm_to_um():
    df = io.load("tracks", b"TRACK_ID,FRAME,X [nm],Y [nm]\n1,3,100,200\n", "a.csv")
    assert df["track"].iloc[0] == 1 and df["x"].iloc[0] == pytest.approx(0.1)


def test_missing_xy_raises():
    with pytest.raises(ValueError):
        io.load("locs", b"frame,intensity\n1,2\n", "a.csv")


def test_traces_wide_and_long():
    T = 20
    wide = "a,b\n" + "\n".join(f"{100 if i < 10 else 0},{50}" for i in range(T))
    df = io.load("traces", wide.encode(), "t.csv")
    assert df.shape == (T, 2)
    long = "trace,frame,intensity\n" + "\n".join(f"{k},{i},{k * 10 + i}" for k in range(2) for i in range(T))
    df2 = io.load("traces", long.encode(), "t.csv")
    assert df2.shape == (T, 2)
    with pytest.raises(ValueError):
        io.load("traces", b"a\n1\n2\n", "t.csv")


def test_uploaded_tables_run_through_tools(tmp_path):
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 3000, (400, 2))
    csv = "frame,x [nm],y [nm]\n" + "\n".join(f"{i % 50},{x:.1f},{y:.1f}" for i, (x, y) in enumerate(xy))
    data = io.load("locs", csv.encode(), "l.csv")
    res = registry.get("ripley").execute(data, {"n_sim": 5})
    assert any(m["label"] == "Max H(r)" for m in res.metrics)
    tr = "frame,x,y,track\n" + "\n".join(f"{i},{0.01 * i},{0.0},0" for i in range(40))
    res = registry.get("msd").execute(io.load("tracks", tr.encode(), "t.csv"), {})
    assert res.metrics
