"""Compute Wikipedia frequency scores for all subregion-separation regions.

Saves three files to --output-dir (default: results/):
  city_frequency.json          {tier: {country: {city_name: stats}}}
  global_north_frequency.json  {country: stats}
  global_south_frequency.json  {country: stats}

Incremental: cached entries are loaded and skipped on re-run.

Usage:
    python scripts/compute_frequency.py [--output-dir results/]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from subregion_separation.frequency import wiki_frequency
from subregion_separation.regions import by_tier, sub_regions


def _load_cache(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _city_key(label: str) -> str:
    return label.split(",")[0].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    city_path  = out / "city_frequency.json"
    north_path = out / "global_north_frequency.json"
    south_path = out / "global_south_frequency.json"

    city_data  = _load_cache(city_path)
    north_data = _load_cache(north_path)
    south_data = _load_cache(south_path)

    city_data.setdefault("global_north", {})
    city_data.setdefault("global_south", {})

    for country in by_tier(2):
        is_north = "north" in country.tags
        tier_key = "global_north" if is_north else "global_south"
        country_cache = north_data if is_north else south_data
        city_tier = city_data[tier_key]
        city_tier.setdefault(country.label, {})

        # Country
        if "log10_monthly_avg" not in country_cache.get(country.label, {}):
            print(f"  Fetching: {country.label}")
            try:
                result = wiki_frequency(country.label)
                country_cache[country.label] = result
                print(f"    log10={result['log10_monthly_avg']:.3f}")
            except Exception as e:
                print(f"    ERROR: {e}")
                country_cache[country.label] = {"error": str(e)}
            time.sleep(1.0)
            (north_path if is_north else south_path).write_text(json.dumps(country_cache, indent=2))
        else:
            v = country_cache[country.label]
            print(f"  Cached: {country.label:<35} log10={v.get('log10_monthly_avg', 'n/a')}")

        # Cities
        for city in sub_regions(country.label, tier=4):
            key = _city_key(city.label)
            if "log10_monthly_avg" not in city_tier[country.label].get(key, {}):
                print(f"    Fetching: {city.label}")
                try:
                    result = wiki_frequency(city.label)
                    city_tier[country.label][key] = result
                    print(f"      log10={result['log10_monthly_avg']:.3f}")
                except Exception as e:
                    print(f"      ERROR: {e}")
                    city_tier[country.label][key] = {"error": str(e)}
                time.sleep(1.0)
                city_path.write_text(json.dumps(city_data, indent=2))
            else:
                v = city_tier[country.label][key]
                print(f"    Cached: {city.label:<45} log10={v.get('log10_monthly_avg', 'n/a')}")

    city_path.write_text(json.dumps(city_data, indent=2))
    north_path.write_text(json.dumps(north_data, indent=2))
    south_path.write_text(json.dumps(south_data, indent=2))
    print(f"\nSaved:\n  {city_path}\n  {north_path}\n  {south_path}")


if __name__ == "__main__":
    main()
