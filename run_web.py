"""Start the Single-Molecule & Super-Resolution Toolkit web app on http://127.0.0.1:8271 (local only).

Usage: python run_web.py [--port 8271] [--reload]
"""
import argparse

import uvicorn


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8271)
    ap.add_argument("--reload", action="store_true")
    a = ap.parse_args()
    uvicorn.run("smlmkit.web.app:app", host="127.0.0.1", port=a.port, reload=a.reload)


if __name__ == "__main__":
    main()
