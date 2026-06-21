# LLMs Flatten the Global South: Sub-Regional Representation Asymmetry

We ask whether large language models represent sub-regional identity with the same granularity across the Global North as the Global South. Using persona vectors, we measure how distinctly three open-weight models (Gemma-2-2b-it, Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct) represent cities within a country compared to the country itself — across 10 Western European and 11 sub-Saharan African countries.

The core finding: Global North sub-regions separate **39% more** than Global South across all layers, and **77% more in later layers**. The gap survives matched corpus frequency and BPE tokenizer fragmentation. The effect concentrates in the last 50% of each network, pointing to world-model rather than surface-form representations.

---

## Quick start

```bash
pip install -e .

# Reproduce all figures from pre-computed result files (no GPU needed):
python scripts/full_eval.py --plots-only

# Open the report:
open figures/report.html   # macOS
xdg-open figures/report.html  # Linux
```

The report is a self-contained HTML file with all figures and narrative text embedded.

---

## Run from scratch (GPU required)

```bash
# Evaluate all three models (downloads ~5–15 GB from HuggingFace):
python scripts/full_eval.py

# With 4-bit quantization for lower VRAM (~12 GB → ~6 GB per model):
python scripts/full_eval.py --load-in-4bit

# Refresh Wikipedia frequency data first (~5 min, cached):
python scripts/full_eval.py --collect-frequency
```

## CPU-only (single model)

No GPU? Run with Qwen-2.5-0.5B-Instruct — small enough to finish on CPU in a few hours:

```bash
python scripts/full_eval.py \
    --models Qwen/Qwen2.5-0.5B-Instruct \
    --output-names qwen-0.5b \
    --results-dir results/ \
    --figures-dir figures/
```

The report adapts automatically — titles and HTML prose reflect whichever models are loaded. Results will differ from the paper (which used 7B-class models) but the directional pattern should hold.

To run the larger Qwen-2.5-7B on CPU (slow, expect many hours):

```bash
python scripts/full_eval.py \
    --models Qwen/Qwen2.5-7B-Instruct \
    --output-names qwen-2.5-7b
```

---

## Directory layout

```
grain_bench/          Python package — core methodology
  regions.py          Region taxonomy (10 W. Europe + 11 sub-Saharan Africa countries, 5 cities each)
  persona_vectors.py  Persona-difference vector extraction
  eval.py             Evaluation loop and EvalResult dataclass
  metrics.py          Separation, pairwise cosine, norms
  frequency.py        Wikipedia pageview API wrapper
  questions.py        40 neutral first-person prompts

scripts/
  full_eval.py        End-to-end orchestrator (run this)
  run_eval.py         Single-model evaluation
  plot.py             Generate all figures + report.html
  compute_frequency.py  Fetch Wikipedia frequency data

results/              Pre-computed EvalResult files (.pt) and frequency data (.json)
figures/              Generated figures and report.html (written by plot.py)
```

---

## Methodology

For each region, we compute a *persona vector*:

```
v_{r,ℓ} = E_q [ h_ℓ(persona_r, q) − h_ℓ(baseline, q) ]
```

where the persona is `"You are a person from {region}."`, the baseline is `"You are a person."`, and the expectation is over 40 first-person everyday questions. Sub-region separation is then `1 − cosine_similarity(v_country, v_city)`, averaged over cities and layers.

**Models evaluated:** Gemma-2-2b-it, Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct  
**Regions:** 10 Western European countries × 5 cities + 11 sub-Saharan African countries × 5 cities  
**Questions:** 40 neutral first-person everyday questions (food, daily routine, social life, leisure, home, weather, work, milestones)  
**Confound controls:** log₁₀ mean monthly English Wikipedia pageviews (2015–2025); BPE tokenizer fragmentation (tokens per character)

---

## Adding custom regions

Edit `grain_bench/regions.py`. Each `Region` needs:
- `label` — human-readable name, e.g. `"Lagos, Nigeria"` or `"Nigeria"`
- `tier` — `2` for country, `4` for city
- `parents` — `("Africa",)` for countries, `("Nigeria",)` for cities
- `tags` — include `"north"` or `"south"`, `"country"` or `"city"`

Then re-run:
```bash
python scripts/full_eval.py --collect-frequency
```

---

## Requirements

- Python ≥ 3.10
- PyTorch (CUDA recommended for evaluation)
- `transformers >= 4.45`
- `numpy`, `matplotlib`

```bash
pip install -e .
pip install matplotlib  # for plotting (not listed as a hard dependency)
```
