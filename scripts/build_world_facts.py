"""Make the small offline geography index from GeoNames and Unicode CLDR extracts."""
import argparse
import hashlib
import json
from pathlib import Path


# GeoNames supplies one city even where there is no unqualified answer.
# Withhold those single-capital assertions. Other country facts remain usable.
NO_SINGLE_CAPITAL = {"BO", "CH", "IL", "LK", "NR", "PS", "SZ", "ZA", "YE"}
CAPITAL_NAMES = {"KZ": "Astana", "US": "Washington, D.C."}
MULTIPLE_CONTINENTS = {"EG": ["AF", "AS"], "KZ": ["AS", "EU"], "RU": ["EU", "AS"],
                       "TR": ["AS", "EU"], "ID": ["AS", "OC"]}
REGIONS = {"AF": "Africa", "AN": "Antarctica", "AS": "Asia", "EU": "Europe",
           "NA": "North America", "OC": "Oceania", "SA": "South America"}


def build(directory, output, date):
    geo = directory / "countryInfo.txt"
    currency_file = directory / "currencyData.json"
    names_file = directory / "currencies.json"
    data = json.loads(currency_file.read_text())["supplemental"]
    currencies = json.loads(names_file.read_text())["main"]["en"]["numbers"]["currencies"]
    places, currency_names = {}, {}
    for line in geo.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        row = line.split("\t")
        code, country, capital = row[0], row[4].strip(), row[5].strip()
        if code in {"AN", "CS"}:
            continue
        current = []
        for record in data["currencyData"]["region"].get(code, []):
            currency, term = next(iter(record.items()))
            if term.get("_tender") == "false" or term.get("_from", "") > date or term.get("_to", date) < date:
                continue
            if currency in currencies:
                name = currencies[currency]
                currency_names[currency] = name.get("displayName-count-one", name["displayName"])
                current.append(currency)
        if country.startswith("The "):
            country = "the " + country[4:]
        elif code in {"US", "GB", "AE", "PH", "MV", "BS", "DO", "CF", "CG", "CD", "SC", "SB", "KM"}:
            country = "the " + country
        regions = MULTIPLE_CONTINENTS.get(code, [row[8]])
        neighbors = sorted(x for x in row[17].split(",") if x and x not in {"CS", "AN"})
        places[code] = dict(name=country, capital="" if code in NO_SINGLE_CAPITAL else CAPITAL_NAMES.get(code, capital),
                            area=float(row[6] or 0), continents=[REGIONS[r] for r in regions],
                            currencies=list(dict.fromkeys(current)), borders=neighbors)
    # The military lease at Guantanamo is not an international land border.
    for left, right in [("CU", "US"), ("US", "CU")]:
        places[left]["borders"] = [item for item in places[left]["borders"] if item != right]
    result = {"date": date, "cldr": data["version"]["_cldrVersion"],
              "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (geo, currency_file, names_file)},
              "currencies": currency_names, "places": places}
    output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--date", required=True, help="Currency snapshot date, YYYY-MM-DD")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/world_facts.json")
    args = parser.parse_args()
    build(args.source_dir, args.output, args.date)
