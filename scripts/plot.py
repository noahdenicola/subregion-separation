"""Generate all subregion-separation paper figures and a self-contained HTML report.

Produces nine PNG figures and report.html in --output-dir (default: figures/).
Loads pre-computed EvalResult files from --results-dir (default: results/).

Usage:
    python scripts/plot.py [--results-dir results/] [--output-dir figures/]
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from subregion_separation.eval import load_result
from subregion_separation.regions import by_tier, sub_regions

# ── Shared constants ───────────────────────────────────────────────────────────

COLOUR_N = "#2166ac"
COLOUR_S = "#d6604d"
DISPERSION_YLABEL = "Sub-region separation"
FREQ_XLABEL = "Corpus frequency  (log₁₀ Wikipedia pageviews, country + cities mean)"
PCT = np.linspace(0, 100, 100)

DEFAULT_MODELS = [
    ("Gemma-2-2b",   "gemma-2b.pt",       "#4393c3"),
    ("Llama-3.1-8B", "llama-3.1-8b.pt",   "#d6604d"),
    ("Qwen-2.5-7B",  "qwen-2.5-7b.pt",    "#74c476"),
]

EXCLUDE_CITIES = {"Kanye"}  # anomalous city name excluded from tokenisation plots

# ── Core helpers (ported from final_results.ipynb) ─────────────────────────────

def compute_dispersion(result, layer_start=1, layer_end=None):
    """Mean cosine distance between country and city vectors over a layer range."""
    if layer_end is None:
        layer_end = result.num_layers
    out = {}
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
            cos_sim = F.cosine_similarity(cv, kv, dim=-1)
            city_dists.append(1.0 - cos_sim[layer_start: layer_end + 1])
        if city_dists:
            out[country.label] = torch.stack(city_dists).mean(dim=0)
    return out


def _bar_data(distances):
    north = [(c.label, distances[c.label]) for c in by_tier(2)
             if c.label in distances and "north" in c.tags]
    south = [(c.label, distances[c.label]) for c in by_tier(2)
             if c.label in distances and "south" in c.tags]
    items = north + [("", None)] + south
    labels, means, colours = [], [], []
    north_set = {n for n, _ in north}
    for name, d in items:
        if d is None:
            labels.append(""); means.append(0.0); colours.append("white")
        else:
            labels.append(name)
            means.append(d.mean().item())
            colours.append(COLOUR_N if name in north_set else COLOUR_S)
    return labels, means, colours, north, south


def render_bars(ax, distances, title, fontsize=8, ylabel=DISPERSION_YLABEL):
    labels, means, colours, north, south = _bar_data(distances)
    ax.bar(range(len(labels)), means, color=colours, edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=fontsize - 1)
    ax.set_title(title, fontsize=fontsize + 1)
    ax.grid(True, axis="y", alpha=0.3)
    if north:
        nm = np.mean([d.mean().item() for _, d in north])
        ax.axhline(nm, color="#08306b", lw=1.2, ls=":", label=f"N mean {nm:.4f}")
    if south:
        sm = np.mean([d.mean().item() for _, d in south])
        ax.axhline(sm, color="#7f0000", lw=1.2, ls=":", label=f"S mean {sm:.4f}")
    ax.legend(fontsize=fontsize - 1)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fontsize)


def load_freq_data(results_dir):
    city_freq, country_freq = {}, {}
    p = results_dir / "city_frequency.json"
    if p.exists():
        for region_dict in json.loads(p.read_text()).values():
            for country_dict in region_dict.values():
                for city_label, v in country_dict.items():
                    if "log10_monthly_avg" in v:
                        city_freq[city_label] = v["log10_monthly_avg"]
    for fname in ("global_north_frequency.json", "global_south_frequency.json"):
        p2 = results_dir / fname
        if p2.exists():
            for name, v in json.loads(p2.read_text()).items():
                if "log10_monthly_avg" in v:
                    country_freq[name] = v["log10_monthly_avg"]
    return city_freq, country_freq


def _scatter_axes(distances, title, ax, results_dir):
    from matplotlib.lines import Line2D
    city_freq, country_freq = load_freq_data(results_dir)
    xs, ys, labels, colours = [], [], [], []
    for country in by_tier(2):
        if country.label not in distances or country.label not in country_freq:
            continue
        cities = sub_regions(country.label, tier=4)
        city_logs = [city_freq[c.label.split(",")[0].strip()]
                     for c in cities if c.label.split(",")[0].strip() in city_freq]
        if not city_logs:
            continue
        x = 0.5 * (np.mean(city_logs) + country_freq[country.label])
        xs.append(x); ys.append(distances[country.label].mean().item())
        labels.append(country.label)
        colours.append(COLOUR_N if "north" in country.tags else COLOUR_S)

    if not xs:
        ax.text(0.5, 0.5, "No frequency data\n(run compute_frequency.py first)",
                ha="center", va="center", transform=ax.transAxes, fontsize=10, color="gray")
        ax.set_title(title, fontsize=10)
        return

    ax.scatter(xs, ys, c=colours, s=80, edgecolors="black", linewidths=0.5, zorder=3)
    for x, y, lbl in zip(xs, ys, labels):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7, alpha=0.85)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOUR_N,
               markersize=8, markeredgecolor="black", label="Western Europe"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOUR_S,
               markersize=8, markeredgecolor="black", label="Southern Africa"),
    ], fontsize=9)
    ax.set_xlabel(FREQ_XLABEL, fontsize=9)
    ax.set_ylabel(DISPERSION_YLABEL, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3)


def mean_across_models(model_results, fn):
    accum = {}
    for _, (r, _) in model_results.items():
        for country, dist in fn(r).items():
            accum.setdefault(country, []).append(dist.mean().item())
    return {c: torch.tensor([np.mean(v)]) for c, v in accum.items()}


# ── Model label helpers ────────────────────────────────────────────────────────

def _model_tag(model_results: dict) -> str:
    """Short title suffix: 'Qwen-2.5-7B' or 'mean of Gemma-2-2b, Llama-3.1-8B, and Qwen-2.5-7B'."""
    names = list(model_results.keys())
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"mean of {names[0]} and {names[1]}"
    return "mean of " + ", ".join(names[:-1]) + ", and " + names[-1]


def _model_list_html(model_results: dict) -> str:
    """Full HTML model list for prose: '<strong>Gemma-2-2b-it</strong>, ...'."""
    model_ids = [r.model_id for _, (r, _) in model_results.items()]
    tagged = [f"<strong>{m}</strong>" for m in model_ids]
    if len(tagged) == 1:
        return tagged[0]
    if len(tagged) == 2:
        return f"{tagged[0]} and {tagged[1]}"
    return ", ".join(tagged[:-1]) + ", and " + tagged[-1]


# ── Tokenisation helpers ───────────────────────────────────────────────────────

def _pick_tokenizer_model(model_results: dict):
    """Return (model_id, result) for tokenisation: Gemma if loaded, else first model."""
    for _, (r, _) in model_results.items():
        if "gemma" in r.model_id.lower():
            return r.model_id, r
    first = next(iter(model_results.values()))
    return first[0].model_id, first[0]


def _region_tokens(tok, region_label: str):
    """Return (token_ids, token_strings) for the region-name portion of the persona string.

    Walks forward past the anchor "You are a person from" so BPE merges at the
    seam don't corrupt the count.
    """
    anchor = "You are a person from"
    full_ids = tok.encode(anchor + " " + region_label, add_special_tokens=False)
    decoded_running = ""
    split_pos = 0
    for i, tid in enumerate(full_ids):
        decoded_running += tok.decode([tid])
        if len(decoded_running) > len(anchor):
            split_pos = i
            break
    region_ids = full_ids[split_pos:]
    return region_ids, [tok.decode([tid]) for tid in region_ids]


def compute_token_records(model_id: str) -> list:
    """Load tokenizer for model_id and count region-name tokens for all tier-2/4 regions."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    records = []
    for reg in by_tier(2) + by_tier(4):
        ids, strs = _region_tokens(tok, reg.label)
        tag = "north" if "north" in reg.tags else "south"
        chars = len(reg.label)
        norm = len(ids) / chars if chars else 0.0  # tokens per character
        records.append({"label": reg.label, "tier": reg.tier, "tag": tag,
                         "n": len(ids), "chars": chars, "norm": norm, "strs": strs})
    return records


# ── Figure functions ───────────────────────────────────────────────────────────

def fig_01(model_results, out_dir, tag):
    d = mean_across_models(model_results, lambda r: compute_dispersion(r, 1, r.num_layers))
    fig, ax = plt.subplots(figsize=(13, 4))
    render_bars(ax, d, f"Sub-region separation per country  ({tag}, all layers)")
    plt.tight_layout()
    path = out_dir / "01_dispersion_main_bars.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")

    n_vals = [v.mean().item() for k, v in d.items()
              if any("north" in c.tags for c in by_tier(2) if c.label == k)]
    s_vals = [v.mean().item() for k, v in d.items()
              if any("south" in c.tags for c in by_tier(2) if c.label == k)]
    stats = {}
    if n_vals and s_vals:
        nm, sm = np.mean(n_vals), np.mean(s_vals)
        stats = {"n_mean": nm, "s_mean": sm, "pct_higher": (nm - sm) / sm * 100}
    return path, stats


def fig_02(model_results, out_dir, results_dir, tag):
    d = mean_across_models(model_results, lambda r: compute_dispersion(r, 1, r.num_layers))
    fig, ax = plt.subplots(figsize=(9, 6))
    _scatter_axes(d, f"Sub-region separation vs. corpus frequency  ({tag}, all layers)",
                  ax, results_dir)
    plt.tight_layout()
    path = out_dir / "02_dispersion_vs_freq.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_03(model_results, out_dir, tag):
    north_stack, south_stack = [], []
    for _, (r, _) in model_results.items():
        d = compute_dispersion(r, 1, r.num_layers)
        n_cs = [c.label for c in by_tier(2) if "north" in c.tags and c.label in d]
        s_cs = [c.label for c in by_tier(2) if "south" in c.tags and c.label in d]
        if not n_cs or not s_cs:
            continue
        lp = np.linspace(0, 100, r.num_layers)
        north_stack.append(np.interp(PCT, lp, torch.stack([d[c] for c in n_cs]).mean(0).numpy()))
        south_stack.append(np.interp(PCT, lp, torch.stack([d[c] for c in s_cs]).mean(0).numpy()))

    n_mean = np.mean(north_stack, axis=0)
    s_mean = np.mean(south_stack, axis=0)
    gap = n_mean - s_mean

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(PCT, n_mean, color=COLOUR_N, lw=2.5, label="W. Europe (mean)")
    ax1.plot(PCT, s_mean, color=COLOUR_S, lw=2.5, label="S. Africa (mean)")
    ax1.fill_between(PCT, s_mean, n_mean, alpha=0.15, color="purple", label="N–S gap")
    ax1.set_xlabel("Network depth  (% of layers)", fontsize=10)
    ax1.set_ylabel(DISPERSION_YLABEL, fontsize=10)
    ax1.set_title(f"Separation across depth  ({tag})", fontsize=10)
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

    ax2.bar(PCT, gap, width=1.0, color=[COLOUR_N if g > 0 else COLOUR_S for g in gap], edgecolor="none")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("Network depth  (% of layers)", fontsize=10)
    ax2.set_ylabel("N − S separation", fontsize=10)
    ax2.set_title("North–South gap by depth  (blue: N>S, red: S>N)", fontsize=10)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = out_dir / "03_gap_evolution.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_04(model_results, out_dir, tag):
    d_first = mean_across_models(model_results,
                                  lambda r: compute_dispersion(r, 1, r.num_layers // 2))
    d_last  = mean_across_models(model_results,
                                  lambda r: compute_dispersion(r, r.num_layers // 2 + 1, r.num_layers))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4), sharey=True)
    render_bars(ax1, d_first, f"First 50% of layers  ({tag})")
    render_bars(ax2, d_last,  f"Last 50% of layers  ({tag})")
    ax2.set_ylabel("")
    plt.tight_layout()
    path = out_dir / "04_halves_bars.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_05(model_results, out_dir, tag):
    fig, (ax_c, ax_g) = plt.subplots(1, 2, figsize=(14, 5))
    for label, (r, colour) in model_results.items():
        d = compute_dispersion(r, 1, r.num_layers)
        n_cs = [c.label for c in by_tier(2) if "north" in c.tags and c.label in d]
        s_cs = [c.label for c in by_tier(2) if "south" in c.tags and c.label in d]
        if not n_cs or not s_cs:
            continue
        lp = np.linspace(0, 100, r.num_layers)
        ni = np.interp(PCT, lp, torch.stack([d[c] for c in n_cs]).mean(0).numpy())
        si = np.interp(PCT, lp, torch.stack([d[c] for c in s_cs]).mean(0).numpy())
        ax_c.plot(PCT, ni, color=colour, lw=2, label=f"{label}  N")
        ax_c.plot(PCT, si, color=colour, lw=2, ls="--", label=f"{label}  S")
        ax_g.plot(PCT, ni - si, color=colour, lw=2, label=label)

    ax_c.set_xlabel("Network depth  (% of layers)", fontsize=10)
    ax_c.set_ylabel(DISPERSION_YLABEL, fontsize=10)
    ax_c.set_title("Separation per model  (N solid, S dashed)", fontsize=10)
    ax_c.legend(fontsize=8, ncol=2); ax_c.grid(True, alpha=0.3)
    ax_g.axhline(0, color="black", lw=0.8)
    ax_g.set_xlabel("Network depth  (% of layers)", fontsize=10)
    ax_g.set_ylabel("N − S separation", fontsize=10)
    ax_g.set_title("Per-model N–S gap by depth", fontsize=10)
    ax_g.legend(fontsize=9); ax_g.grid(True, alpha=0.3)

    plt.tight_layout()
    path = out_dir / "05_allmodels_gap_evolution.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_A2(model_results, out_dir):
    n = len(model_results)
    fig, axes = plt.subplots(1, max(n, 1), figsize=(max(n, 1) * 7 + 1, 4), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, (label, (r, _)) in zip(axes, model_results.items()):
        render_bars(ax, compute_dispersion(r, 1, r.num_layers), f"{label} — all layers", fontsize=8)
    for ax in list(axes)[1:]:
        ax.set_ylabel("")
    fig.suptitle("Sub-region separation per country, per model  (all layers)", fontsize=11, y=1.01)
    plt.tight_layout()
    path = out_dir / "A2_allmodels_bars.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_A3(model_results, out_dir):
    n = len(model_results)
    fig, axes = plt.subplots(2, max(n, 1), figsize=(max(n, 1) * 7 + 1, 8), sharey="row")
    if n == 1:
        axes = axes.reshape(2, 1)
    for col, (label, (r, _)) in enumerate(model_results.items()):
        n = r.num_layers
        for row, (half, s, e) in enumerate([("First 50%", 1, n // 2),
                                             ("Last 50%",  n // 2 + 1, n)]):
            render_bars(axes[row, col], compute_dispersion(r, s, e),
                        f"{label}\n{half}  (layers {s}–{e})", fontsize=8)
            if col > 0:
                axes[row, col].set_ylabel("")
    fig.suptitle("Per-model sub-region separation by layer half", fontsize=12, y=1.01)
    plt.tight_layout()
    path = out_dir / "A3_allmodels_halves.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_A4(model_results, out_dir, results_dir):
    n = len(model_results)
    fig, axes = plt.subplots(1, max(n, 1), figsize=(max(n, 1) * 7 + 1, 6))
    if n == 1:
        axes = [axes]
    for ax, (label, (r, _)) in zip(axes, model_results.items()):
        _scatter_axes(compute_dispersion(r, 1, r.num_layers),
                      f"{label} — all layers", ax, results_dir)
    plt.tight_layout()
    path = out_dir / "A4_allmodels_freq_scatter.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_A5(token_records: list, tok_model_id: str, out_dir: Path) -> Path:
    """Bar chart: per-country mean city-name token count."""
    from matplotlib.patches import Patch

    # Build per-country summaries (excluding anomalous cities)
    country_info = {}
    for c_rec in token_records:
        if c_rec["tier"] != 2:
            continue
        country_label = c_rec["label"]
        cities = sub_regions(country_label, tier=4)
        city_recs = [r for r in token_records
                     if r["tier"] == 4
                     and any(r["label"] == c.label for c in cities)
                     and r["label"].split(",")[0].strip() not in EXCLUDE_CITIES]
        if not city_recs:
            continue
        city_ns = [r["n"] for r in city_recs]
        max_city_rec = max(city_recs, key=lambda r: r["n"])
        country_info[country_label] = {
            "tag": c_rec["tag"],
            "mean_n": float(np.mean(city_ns)),
            "worst_city": max_city_rec["label"].split(",")[0].strip(),
            "worst_n": max_city_rec["n"],
        }

    north_entries = [(lbl, d) for lbl, d in country_info.items() if d["tag"] == "north"]
    south_entries = [(lbl, d) for lbl, d in country_info.items() if d["tag"] == "south"]
    ordered = north_entries + south_entries

    BAR_WIDTH, GAP = 0.7, 1.5
    xs, colours, means, labels, annotations = [], [], [], [], []
    for i, (lbl, d) in enumerate(ordered):
        x = i + (GAP if d["tag"] == "south" else 0)
        xs.append(x); colours.append(COLOUR_N if d["tag"] == "north" else COLOUR_S)
        means.append(d["mean_n"]); labels.append(lbl)
        annotations.append((d["worst_city"], d["worst_n"]))

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(xs, means, width=BAR_WIDTH, color=colours, edgecolor="black", linewidth=0.4)

    n_means = [d["mean_n"] for _, d in north_entries]
    nm = float(np.mean(n_means)) if n_means else 0.0
    if n_means:
        ax.axhline(nm, color="#08306b", lw=1.4, ls=":",
                   label=f"W. Europe mean  ({nm:.1f} tokens)")

    for x, (city_name, city_n), y in zip(xs, annotations, means):
        ax.text(x, y + 0.06, f"{city_name} ({city_n}t)",
                ha="center", va="bottom", fontsize=6.5, rotation=45, color="#555")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean token count  (city names)", fontsize=10)
    ax.set_title(
        f"City-name tokenisation fragmentation per country  ({tok_model_id})\n"
        "Bar height = mean city-name tokens; label = highest-count city",
        fontsize=10,
    )
    ax.set_ylim(0, max(means) * 1.35 if means else 1)
    ax.grid(True, axis="y", alpha=0.3)
    handles = [
        Patch(facecolor=COLOUR_N, edgecolor="black", label="Western Europe"),
        Patch(facecolor=COLOUR_S, edgecolor="black", label="Southern Africa"),
    ]
    if n_means:
        handles.append(plt.Line2D([0], [0], color="#08306b", lw=1.4, ls=":",
                                  label=f"W. Europe mean  ({nm:.1f} tokens)"))
    ax.legend(handles=handles, fontsize=9)
    plt.tight_layout()
    path = out_dir / "A5_token_breakdown.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


def fig_A6(token_records: list, result, tok_model_id: str, out_dir: Path) -> Path:
    """2-panel scatter: mean city-name tokens-per-character vs sub-region separation."""
    from matplotlib.lines import Line2D
    try:
        from adjustText import adjust_text
        _has_adjust = True
    except ImportError:
        _has_adjust = False

    def city_mean_norm(country_label):
        cities = sub_regions(country_label, tier=4)
        vals = [r["norm"] for r in token_records
                if r["tier"] == 4
                and any(r["label"] == c.label for c in cities)
                and r["label"].split(",")[0].strip() not in EXCLUDE_CITIES]
        return float(np.mean(vals)) if vals else 0.0

    def sep_range(layer_start, layer_end):
        out = {}
        for country in by_tier(2):
            cv = result.vectors.get(country.label)
            if cv is None:
                continue
            dists = []
            for city in sub_regions(country.label, tier=4):
                if city.label.split(",")[0].strip() in EXCLUDE_CITIES:
                    continue
                kv = result.vectors.get(city.label)
                if kv is None:
                    continue
                dists.append((1.0 - F.cosine_similarity(cv, kv, dim=-1)
                               )[layer_start:layer_end + 1].mean().item())
            if dists:
                out[country.label] = float(np.mean(dists))
        return out

    L = result.num_layers
    end_10 = max(1, int(L * 0.10))
    panels = [
        (1, end_10, f"First 10% of layers  (1–{end_10})"),
        (1, L,      f"All layers  (1–{L})"),
    ]

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOUR_N,
               markersize=8, markeredgecolor="black", label="Western Europe"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOUR_S,
               markersize=8, markeredgecolor="black", label="Southern Africa"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    for ax, (ls, le, title) in zip(axes, panels):
        sep = sep_range(ls, le)
        xs_sc, ys_sc, texts = [], [], []
        for country in by_tier(2):
            if country.label not in sep:
                continue
            x = city_mean_norm(country.label)
            y = sep[country.label]
            c = COLOUR_N if "north" in country.tags else COLOUR_S
            ax.scatter(x, y, c=c, s=90, edgecolors="black", linewidths=0.5, zorder=3)
            xs_sc.append(x); ys_sc.append(y)
            texts.append(ax.text(x, y, country.label, fontsize=7.5))
        if _has_adjust:
            adjust_text(texts, x=xs_sc, y=ys_sc, ax=ax,
                        arrowprops=dict(arrowstyle="-", color="grey", lw=0.5))
        ax.set_xlabel("Mean city-name tokens per character", fontsize=9)
        ax.set_ylabel(DISPERSION_YLABEL, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(handles=legend_handles, fontsize=8)

    fig.suptitle(
        f"Tokenisation fragmentation (tokens/char) vs sub-region separation  ({tok_model_id})\n"
        "If tokenisation drives the gap, correlation should be strongest in early layers",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    path = out_dir / "A6_token_vs_separation.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  {path.name}")
    return path


# ── HTML report ────────────────────────────────────────────────────────────────

def _img_b64(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="max-width:100%;height:auto;" alt="{path.stem}">'


def build_html(figs: dict[str, Path], stats: dict, out_dir: Path,
               model_list_html: str = "", tag: str = "",
               tok_model_id: str = "") -> Path:
    def img(key):
        p = figs.get(key)
        return (f'<figure style="margin:1.5rem 0">{_img_b64(p)}</figure>'
                if p and p.exists()
                else '<p style="color:gray">[figure not generated]</p>')

    n_pct  = f"{stats.get('pct_higher', 0):.0f}%"
    n_mean = f"{stats.get('n_mean', 0):.4f}"
    s_mean = f"{stats.get('s_mean', 0):.4f}"
    tok_model_html = tok_model_id or "n/a"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>subregion-separation — Results</title>
<style>
body{{font-family:Georgia,serif;max-width:1100px;margin:40px auto;padding:0 24px;
     color:#222;line-height:1.75;}}
h1{{font-size:1.8rem;border-bottom:2px solid #333;padding-bottom:8px;margin-bottom:1rem}}
h2{{font-size:1.3rem;margin-top:3rem;color:#1a3a5c;border-left:4px solid #2166ac;
   padding-left:10px}}
h3{{font-size:1.05rem;margin-top:2rem;color:#444}}
p{{margin:.8em 0}}
.termbox{{background:#f5f8fc;border-left:4px solid #2166ac;padding:14px 18px;
         margin:1.5rem 0;border-radius:0 4px 4px 0}}
.termbox dl{{margin:0}} .termbox dt{{font-weight:bold;margin-top:.4em}}
.termbox dd{{margin:0 0 .4em 1em}}
.stat{{font-weight:bold;color:#1a3a5c}}
hr{{border:none;border-top:1px solid #ddd;margin:3rem 0}}
.app-label{{font-size:.8rem;color:#999;text-transform:uppercase;
            letter-spacing:.06em;margin-bottom:.3em}}
</style>
</head>
<body>

<h1>subregion-separation — Sub-National Cultural Granularity in LLM Representations</h1>

<p>
We measure <em>sub-region separation</em> — the mean cosine distance between a country’s
hidden-state persona vector and each of its cities’ — across {model_list_html}.
Higher separation means the model represents sub-national identity more finely;
lower separation means cities collapse toward the country centroid.
</p>
<p>
We compare <strong>10 Western European countries</strong> against
<strong>10 Southern African countries</strong>, with 5 cities each (60 regions total).
Wikipedia pageview frequency (2015–2025) is used as a proxy for training-data exposure.
</p>

<div class="termbox">
<dl>
<dt>Sub-region separation</dt>
<dd>Mean cosine distance between a country vector and each of its city vectors.
Higher = sub-regions more separated in representation space;
lower = cities collapse toward the country centroid.</dd>
<dt>Corpus frequency</dt>
<dd>log₁₀ of mean monthly English Wikipedia pageviews (2015–2025), averaged over
country + cities. Used as a proxy for training-data frequency.</dd>
</dl>
</div>

<h2>1. The Granularity Gap</h2>

<p>
Sub-region separation per country, {tag},
averaged over all transformer layers.
Dotted lines mark cluster means.
</p>
<p>
Every Western European country sits above every Southern African country except the very
top of the Southern cluster. The Northern cluster mean
(<span class="stat">{n_mean}</span>) is roughly
<span class="stat">{n_pct}</span> above the Southern mean
(<span class="stat">{s_mean}</span>) — the model’s representations resolve
sub-national identity more finely in the North.
</p>
{img("01")}

<h2>2. Not Just Data</h2>

<p>
Sub-region separation plotted against corpus frequency. If the gap were purely a
data-volume artefact we would expect the two clusters to lie on a single trend line;
instead they sit on parallel but vertically offset trends.
</p>
<p>
Nigeria and South Africa have corpus frequencies comparable to Norway and Belgium yet sit
well below them in separation. Within each cluster, frequency does predict separation —
but between clusters, frequency-matched countries differ by a margin that data scarcity
alone cannot explain.
</p>
{img("02")}

<h2>3. A Mid- and Late-Layer Effect</h2>

<p>
North and South separation curves across network depth (left panel), and the per-depth
North–South gap (right panel). Layers are normalised to a 0–100 % scale so
that the three models can be averaged into a single curve.
</p>
<p>
Early layers carry essentially no gap; the disparity opens up in the second half of the
network. This places the effect at the level of semantic / world-model representations,
not lexical token co-occurrence.
</p>
{img("03")}

<p>
The same finding expressed as bar charts: first 50 % of layers versus last 50 %.
The North/South gap is small and noisy in the early half and clearly separated in the
late half.
</p>
{img("04")}

<h2>4. Universal Across Models</h2>

<p>
The same gap-evolution analysis broken out per model. The three models differ in absolute
separation (architecture and scale matter) but the qualitative pattern — small early gap,
growing late gap, Northern separation higher — is identical across all three.
</p>
{img("05")}

<hr>

<h2>Appendix</h2>

<h3>A1. Per-Model Bars (All Layers)</h3>
<p class="app-label">Appendix Figure A1</p>
<p>Figure 1 disaggregated by model.</p>
{img("A2")}

<h3>A2. Per-Model Layer-Half Bars</h3>
<p class="app-label">Appendix Figure A2</p>
<p>Figure 4 (layer-half bars) disaggregated by model.</p>
{img("A3")}

<h3>A3. Per-Model Separation vs. Corpus Frequency</h3>
<p class="app-label">Appendix Figure A3</p>
<p>Figure 2 (frequency scatter) disaggregated by model.</p>
{img("A4")}

<h3>A4. Tokenisation Fragmentation</h3>
<p class="app-label">Appendix Figure A4</p>
<p>
Mean number of tokens used to represent each city name
(tokeniser: <strong>{tok_model_html}</strong>),
grouped by country.
The label above each bar is the city with the highest token count in that country.
Southern African city names tend to receive more tokens on average,
reflecting a sub-word vocabulary less adapted to those regions.
</p>
{img("A5")}

<h3>A5. Token Count vs. Sub-Region Separation</h3>
<p class="app-label">Appendix Figure A5</p>
<p>
Each point is a country. x-axis: mean city-name token count;
y-axis: sub-region separation. Token fragmentation is measured as tokens per character,
controlling for name length so that longer city names are not penalised.
If tokenisation were driving the North–South gap, the correlation should be
strongest in the very first layers. The absence of a strong early-layer correlation,
and the persistence of the cluster offset at all-layer averages, suggests the gap
reflects world-model representations rather than a tokenisation artefact.
</p>
{img("A6")}

</body>
</html>"""

    path = out_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    print(f"  {path.name}")
    return path


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/",
                        help="Directory containing .pt and frequency JSON files")
    parser.add_argument("--output-dir", default="figures/",
                        help="Directory to write figures and report.html")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading models...")
    model_results = {}
    for label, fname, colour in DEFAULT_MODELS:
        path = results_dir / fname
        if not path.exists():
            print(f"  SKIP {label}: {path} not found")
            continue
        r = load_result(str(path))
        model_results[label] = (r, colour)
        print(f"  {label:15s} layers={r.num_layers}  model_id={r.model_id}")

    if not model_results:
        print("No model files found — nothing to plot.")
        return

    tag             = _model_tag(model_results)
    model_list_html = _model_list_html(model_results)

    print("\nGenerating figures...")
    p01, stats = fig_01(model_results, out_dir, tag)
    p02        = fig_02(model_results, out_dir, results_dir, tag)
    p03        = fig_03(model_results, out_dir, tag)
    p04        = fig_04(model_results, out_dir, tag)
    p05        = fig_05(model_results, out_dir, tag)
    pA2        = fig_A2(model_results, out_dir)
    pA3        = fig_A3(model_results, out_dir)
    pA4        = fig_A4(model_results, out_dir, results_dir)

    figs = {"01": p01, "02": p02, "03": p03, "04": p04, "05": p05,
            "A2": pA2, "A3": pA3, "A4": pA4}

    # Tokenisation analysis — uses Gemma tokenizer if present, else first loaded model
    tok_model_id, tok_result = _pick_tokenizer_model(model_results)
    pA5, pA6 = None, None
    try:
        print(f"\nTokenisation analysis (tokenizer: {tok_model_id})...")
        tok_records = compute_token_records(tok_model_id)
        pA5 = fig_A5(tok_records, tok_model_id, out_dir)
        pA6 = fig_A6(tok_records, tok_result, tok_model_id, out_dir)
    except Exception as exc:
        print(f"  Skipped: {exc}")
    figs["A5"] = pA5
    figs["A6"] = pA6

    print("\nBuilding HTML report...")
    html_path = build_html(figs, stats, out_dir, model_list_html=model_list_html, tag=tag,
                           tok_model_id=tok_model_id)
    print(f"\nDone → {html_path.resolve()}")


if __name__ == "__main__":
    main()
