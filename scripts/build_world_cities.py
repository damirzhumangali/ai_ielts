"""Extract large city names and country codes from the original GeoNames cities15000.zip."""
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile


def extract(source, output):
    names = {}
    with zipfile.ZipFile(source) as archive:
        with io.TextIOWrapper(archive.open("cities15000.txt"), encoding="utf8") as rows:
            for line in rows:
                fields = line.split("\t")
                if fields[6] != "P" or not fields[14].isdigit() or int(fields[14]) < 100000:
                    continue
                for name in {fields[1], fields[2]}:
                    if name and len(name) <= 65:
                        names.setdefault(name, set()).add(fields[8])
    output.write_bytes(gzip.compress(json.dumps({k: sorted(v) for k, v in names.items()},
        ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(), mtime=0))


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "data/world_cities.json.gz")
