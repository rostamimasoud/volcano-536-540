"""Compare two local NOAA study 19884 files with the unsmoothed P39 subset."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "data/plot/summer_context/proxy_530_550.csv"
SOURCE = ("tempanom-JJA", "tempanom-JJA-", "tempanom-JJA+")
TARGET = ("anomaly_degC", "reported_lower_degC", "reported_upper_degC")
SITES = {"Alps": "alps2016temp.txt", "Altai": "altai2016temp.txt"}

def extract(path):
    # The original files have commented metadata and a tab-separated header.
    # Latin-1 preserves the ASCII numeric columns in either historical encoding.
    with path.open("r", encoding="latin-1", newline="") as f:
        for line in f:
            if line.strip().startswith("age_AD\t"):
                keys = [word.strip() for word in line.split("\t")]
                break
        else:
            raise ValueError(f"{path.name} is missing the age_AD header")
        indices = [keys.index(k) for k in SOURCE]
        found = {}
        for raw in csv.reader(f, delimiter="\t"):
            if not raw or not raw[0].strip() or raw[0].lstrip().startswith("#"):
                continue
            year = int(raw[0].strip())
            if 530 <= year <= 550:
                if year in found:
                    raise ValueError(f"Duplicate source record in {path.name}, year {year}")
                found[year] = tuple(Decimal(raw[i].strip()) for i in indices)
    if set(found) != set(range(530, 551)):
        raise ValueError(f"Incomplete years in {path.name}")
    return found

def verify(folder, table=TABLE):
    with table.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != 42:
        raise ValueError("Expected 42 region-year records")
    by_key = {(v["site"], int(v["year"])): v for v in data}
    if len(by_key) != len(data):
        raise ValueError("Duplicate region-year")
    for site, filename in SITES.items():
        for year, values in extract(folder / filename).items():
            row = by_key[site, year]
            if row["raw_source_label"].lower() != filename or row["dataset_doi"] != "10.25921/w7sr-x735":
                raise ValueError(f"Source mismatch for {site} {year}")
            if tuple(Decimal(row[k]) for k in TARGET) != values:
                raise ValueError(f"Different reconstruction or bounds in {site} {year}")
    print("Matched 42 site-years and 126 reported values exactly.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)

