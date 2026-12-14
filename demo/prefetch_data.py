#!/usr/bin/env python3
"""
prefetch_data.py — download the whole DeltaSAT database into the cache once.

Used when building the server image, so visitors never wait for downloads
and the running server never calls the GitHub API (set DATA_OFFLINE=1).

    python prefetch_data.py                 # water indices + gauge records
    python prefetch_data.py --kinds fused   # only the fused index

Files go to WORK_DIR/_geodata and WORK_DIR/_hydro (WORK_DIR defaults to
./_jobs), the same places the toolkit reads them from. Set GITHUB_TOKEN if
GitHub's API rate limit stops the download.
"""
from __future__ import annotations

import argparse
import os
import sys

# prefetching must list the database, whatever the server will use later
os.environ["DATA_OFFLINE"] = "0"

import geodata  # noqa: E402
import hydro    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kinds", nargs="+", default=["fused", "mndwi"],
                    choices=sorted(geodata.FOLDERS),
                    help="water-index folders to download "
                         "(default: fused mndwi, the two the toolkit offers)")
    args = ap.parse_args()

    for kind in args.kinds:
        files = geodata.fetch(kind, log=print)
        print(f"✓ {kind}: {len(files)} GeoTIFFs in {geodata.folder(kind)}")

    stations = hydro.station_table(log=print)
    got = 0
    for stem in hydro._FILE_STEMS:
        try:
            hydro._download(f"{stem}.csv", log=print)
            got += 1
        except Exception as exc:
            print(f"! gauge file {stem}.csv not downloaded: {exc}")
    print(f"✓ gauges: {len(stations)} stations, {got} water-level files "
          f"in {hydro.CACHE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
