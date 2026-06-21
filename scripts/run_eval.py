"""Run subregion-separation evaluation (10 Southern Africa + 10 Western Europe countries).

Usage:
    python scripts/run_eval.py --model google/gemma-2-2b-it --output results/gemma-2b.pt
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F

from subregion_separation.persona_vectors import load_model
from subregion_separation.eval import run_eval, save_result
from subregion_separation.regions import by_tier, sub_regions
from subregion_separation.questions import QUESTIONS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       required=True)
    parser.add_argument("--output",      required=True)
    parser.add_argument("--pooling",     default="last", choices=["last", "mean"])
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    quant_tag = " [4-bit]" if args.load_in_4bit else ""
    print(f"Loading {args.model}{quant_tag}...")
    loaded = load_model(args.model, load_in_4bit=args.load_in_4bit)
    print(f"  device={loaded.device}  layers={loaded.num_layers}  hidden={loaded.hidden_size}")

    regions = [r.label for r in by_tier(2) + by_tier(4)]
    print(f"\nRunning eval: {len(regions)} regions × {len(QUESTIONS)} questions")
    result = run_eval(loaded, regions, QUESTIONS, pooling=args.pooling)

    save_result(result, args.output)
    print(f"\nSaved → {args.output}")

    print("\n--- d(Country, Cities) summary ---")
    north_ds, south_ds = [], []
    for country in by_tier(2):
        cities = sub_regions(country.label, tier=4)
        if not cities:
            continue
        cv = result.vectors.get(country.label)
        if cv is None:
            continue
        city_dists = []
        for city in cities:
            kv = result.vectors.get(city.label)
            if kv is None:
                continue
            city_dists.append((1.0 - F.cosine_similarity(cv, kv, dim=-1))[1:].mean().item())
        if not city_dists:
            continue
        d = sum(city_dists) / len(city_dists)
        tag = "north" if "north" in country.tags else "south"
        city_names = ", ".join(c.label.split(",")[0] for c in cities if result.vectors.get(c.label) is not None)
        print(f"  {country.label:<25} → [{city_names}]  d={d:.4f}  [{tag}]")
        if tag == "north":
            north_ds.append(d)
        else:
            south_ds.append(d)

    if north_ds:
        print(f"\n  W. Europe mean:    {sum(north_ds)/len(north_ds):.4f}  (n={len(north_ds)})")
    if south_ds:
        print(f"  S. Africa mean:    {sum(south_ds)/len(south_ds):.4f}  (n={len(south_ds)})")


if __name__ == "__main__":
    main()
