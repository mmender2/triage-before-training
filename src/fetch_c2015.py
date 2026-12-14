"""Download the public PhysioNet/CinC Challenge 2015 training set (750 records, ODC-BY 1.0) to data/challenge2015."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "challenge2015"
BASE = "https://physionet.org/files/challenge-2015/1.0.0/training"


def get(name, dest):
    if dest.exists() and dest.stat().st_size:
        return
    for _ in range(5):
        try:
            r = requests.get(f"{BASE}/{name}", timeout=300)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except requests.RequestException:
            continue
    raise SystemExit(f"could not download {name}")


def main() -> None:
    (OUT / "training").mkdir(parents=True, exist_ok=True)
    for f in ("ALARMS", "RECORDS"):
        get(f, OUT / f)
    recs = (OUT / "RECORDS").read_text().split()
    names = [f"{r}{ext}" for r in recs for ext in (".hea", ".mat")]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda n: get(n, OUT / "training" / n), names))
    print(f"downloaded {len(recs)} records to {OUT}")


if __name__ == "__main__":
    main()
