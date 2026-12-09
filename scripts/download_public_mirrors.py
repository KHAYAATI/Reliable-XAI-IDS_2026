"""Download the two public-mirror files used for the experiments reported in the manuscript, and verify
their SHA-256 against the values recorded when the experiments were run (2026-12-04).

UNSW-NB15 official train/test partition (Moustafa & Slay; official page:
  https://research.unsw.edu.au/projects/unsw-nb15-dataset). Mirror: GitHub InitRoot/UNSW_NB15,
  'feature coded' CSVs (categorical fields proto/service/state replaced by integer codes listed in
  'Feature Coding.txt'; attack_cat removed). In this copy the file names are swapped: the file named
  *testing-set.csv holds 175,341 records (the official training partition) - the loader detects this by
  record count.
TON_IoT Train_Test_Network (Moustafa et al.; official page:
  https://research.unsw.edu.au/projects/toniot-datasets). Mirror: GitHub
  thawatchai2799/SecurityArchitectureSmartCityIoT, data/TON_IoT_Train_Test_Network.csv.

Mirrors are not the official distribution. If you have the official files, put them in the same folders;
the loaders accept both (official UNSW files with text categories are also supported).
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "UNSW": ("https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/UNSW_NB15.zip",
             "1389c2ff5c49160c370e07d38aeb565f8468bcac579d9d2381cc9a826b3b3ad6", ROOT / "data/raw/UNSW-NB15-partition"),
    "UNSW_CODING": ("https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/Feature%20Coding.txt", None,
                    ROOT / "data/raw/UNSW-NB15-partition"),
    "TON": ("https://raw.githubusercontent.com/thawatchai2799/SecurityArchitectureSmartCityIoT/main/data/TON_IoT_Train_Test_Network.csv",
            "3019999cb8a94172c2d24bdaa5cec64ffa308768ae3835938b786eb42657405d", ROOT / "data/raw/TON_IoT-network"),
}
CSV_SHA = {"UNSW_NB15_testing-set.csv": "46b708f80b598d69f5365a964ee9a5395c9d6ecd943f135b22adecf4a5c68d71",
           "UNSW_NB15_training-set.csv": "9a2cfb991d81f49e57415aa15a466df433b0026c75de0a25d1bf8e6905f24754"}


def get(url):
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def main():
    ok = True
    for key, (url, sha, out) in FILES.items():
        out.mkdir(parents=True, exist_ok=True)
        print("downloading", url)
        data = get(url)
        h = hashlib.sha256(data).hexdigest()
        if sha and h != sha:
            print(f"  WARNING sha256 mismatch for {key}: {h} (expected {sha}) - the mirror changed; results may differ")
            ok = False
        if key == "UNSW":
            zipfile.ZipFile(io.BytesIO(data)).extractall(out)
            for name, s in CSV_SHA.items():
                hh = hashlib.sha256((out / name).read_bytes()).hexdigest()
                print(f"  {name}: {'OK' if hh == s else 'MISMATCH ' + hh}")
        elif key == "UNSW_CODING":
            (out / "feature_coding.txt").write_bytes(data)
        else:
            (out / "train_test_network.csv").write_bytes(data)
        print("  sha256", h)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
