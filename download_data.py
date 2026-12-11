"""Download the SHED 2024 and SCF 2025 public microdata from the Federal Reserve.

    python download_data.py
    python shed_capacity.py      # -> data/calibration_shed.json
    python scf_giving.py         # -> data/calibration_scf.json

The friendship matrix and the county data of Chetty et al. (2022)
(data/100_x_100_friendship_matrix.csv, data/social_capital_county.csv) are
included; they come from https://www.socialcapital.org and
https://opportunityinsights.org/data/.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    "shed": "https://www.federalreserve.gov/consumerscommunities/files/SHED_public_use_data_2024_(CSV).zip",
    "scf2025": "https://www.federalreserve.gov/econres/files/scf2025s.zip",
}


def main() -> None:
    for folder, url in SOURCES.items():
        out = DATA / folder
        out.mkdir(parents=True, exist_ok=True)
        target = out / Path(url).name
        if not target.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, target)
        with zipfile.ZipFile(target) as z:
            z.extractall(out)


if __name__ == "__main__":
    main()
