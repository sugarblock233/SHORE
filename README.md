# SHORE: Parallel Decoding of Masked Diffusion LLMs under Spatial Uncertainty

[![arXiv](https://img.shields.io/badge/arXiv-2612.20394-b31b1b.svg)](https://arxiv.org/abs/2612.20394)

Official PyTorch implementation of **SHORE** (**S**patial **H**orizon, **O**rdering, and **RE**pulsion), a training-free parallel decoder for masked diffusion large language models (dLLMs).

---

## Overview

Masked diffusion LLMs such as **LLaDA-8B** (`delta = 0`) and **Dream-7B** (`delta = 1`) generate text in parallel under a fixed forward-pass budget `B`, introducing spatial uncertainty at two coupled scales:

1. **Global Boundary Horizon (`shore/horizon.py`)**: Estimates an `O(L)` online change-point posterior over the end-of-sequence cut `h` from slot-wise stop probabilities, separating active content from tail padding, scaling per-pass commit quotas by wavefront entropy, and revising premature stops or seam commits strictly within the `B`-pass budget.
2. **Wavefront Ordering & Readout-Aligned Repulsion (`shore/repulsion.py`)**: Advances an active candidate wavefront with certainty escape, aligns `W = 9` token probability footprints to each backbone's readout coordinate (`delta in {0, 1}`), and combines Bhattacharyya overlap, local dilation, 2-slot lexical anti-stutter, and optional last-layer attention coupling (`SHORE` vs. attention-free `SHORE-Fast`).
3. **Horizon-Guided Active-Band Dual KV Caching (`shore/kv_cache.py`)**: Freezes both committed left prefixes and horizon-padded `<eos>` tails, running Transformer layers and `lm_head` only across the active frontier band.
4. **Base Model Structural Stop Horizon (`shore/base_horizon.py`)**: Feeds non-EOS structural stop evidence (sustained multi-newline tails and rollover delimiters) into the unchanged change-point horizon for unaligned Base checkpoints.

All experiments share **one frozen set of hyperparameters (`W = 9`)** across models, canvas lengths, languages, and budgets.

---

## Repository Structure

```text
SHORE/
├── shore/
│   ├── __init__.py        # Public package exports
│   ├── config.py          # Frozen W=9 hyperparameters & {H, O, R} ablation specs
│   ├── backend.py         # Unified frozen BF16 wrapper for LLaDA (delta=0) & Dream (delta=1)
│   ├── horizon.py         # O(L) online change-point horizon posterior (Section 3.1)
│   ├── repulsion.py       # Wavefront bonus & readout-aligned repulsion (Section 3.2)
│   ├── sampler.py         # Fixed-budget SHORE parallel decoding loop (Algorithm 1)
│   ├── base_horizon.py    # Structural stop horizon for unaligned Base dLLMs
│   └── kv_cache.py        # Prefix-KV & Horizon Active-Band Dual-KV engines
├── data/
│   ├── README.md          # Upstream benchmark links, licenses & subset specifications
│   └── subsets/           # Fixed pilot and non-pilot 0-based row-index lists
├── generate.py            # Single-prompt generation CLI
└── tests/
    └── test_shore_core.py # Offline unit tests (invariants, DPI Prop. 4, Dual-KV, Base horizon)
```

---

## Installation

Requires Linux with Python 3.10+. Tested with **PyTorch 2.5.1** and **Transformers 4.46.3** (both LLaDA and Dream checkpoints use custom modeling code via `trust_remote_code=True`; review checkpoint code and optionally pin a commit via `--revision` before loading).

```bash
git clone https://github.com/sugarblock233/SHORE.git
cd SHORE
python -m pip install -e .
```

Run the offline smoke test and unit test suite (no GPU or checkpoint download required):

```bash
python generate.py --mock --prompt 'What is 2 + 2?' --steps 4 --canvas-len 16
python -m unittest discover -s tests -v
```

---

## Quick Start

### 1. Single-Prompt Generation (`generate.py`)

```bash
# LLaDA-8B-Instruct with SHORE (B=64 passes, L=256 canvas)
python generate.py \
  --model llada \
  --variant shore \
  --canvas-len 256 \
  --steps 64 \
  --prompt "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"

# Dream-v0-Instruct-7B with SHORE-Fast + Horizon Active-Band Dual-KV Caching
python generate.py \
  --model dream \
  --variant shore_fast \
  --kv-cache dual \
  --canvas-len 512 \
  --steps 64 \
  --prompt 'Write a Python function `min_cost_climbing_stairs(cost: list[int]) -> int`.'

# Unaligned Base checkpoint with structural stop horizon (gsm8k, math500, or humaneval)
python generate.py \
  --model llada \
  --base \
  --base-task humaneval \
  --variant shore_fast \
  --canvas-len 512 \
  --steps 64 \
  --prompt 'def add(a: int, b: int) -> int:\n    """Return the sum of a and b."""\n'
```

You can override HuggingFace Hub IDs via `--model-path /path/to/checkpoint` (plus optional `--revision <commit>`) or environment variables (`LLADA_MODEL_PATH`, `DREAM_MODEL_PATH`, `LLADA_BASE_MODEL_PATH`, `DREAM_BASE_MODEL_PATH`).

### 2. Python API

```python
from shore import ModelBackend, decode_shore

backend = ModelBackend.from_pretrained("dream", device="cuda")
prompt_str = backend.tokenizer.apply_chat_template(
    [{"role": "user", "content": "Solve 3x + 7 = 22 step by step and put the answer in \\boxed{}."}],
    tokenize=False,
    add_generation_prompt=True,
)
prompt_ids = backend.tokenizer.encode(prompt_str, add_special_tokens=False)

result = decode_shore(
    backend,
    prompt_ids,
    canvas_len=256,
    nfe_budget=64,
    variant="shore",  # or "shore_fast" / "shore_core"
)
print(result["gen_text"])
```

### 3. Supported Variants (`shore/config.py`)

Pass any key in `SHORE_ABLATION_SPECS` to `--variant` or `decode_shore(..., variant=...)`:

- **Named variants**: `shore`, `shore_fast`, `shore_core`
- **`2^3` `{H, O, R}` factorial lattice**: `lat_000`, `lat_100`, `lat_010`, `lat_001`, `lat_110`, `lat_101`, `lat_011`, `lat_111`
- **Repulsion sub-terms**: `sub_stutter_only`, `sub_attn_only`, `sub_kernel_only`, `sub_bc_only`, `sub_no_bc`
- **Horizon & scale ablations**: `hard_map`, `naive_horizon`, `scale_w1`, `scale_w2`, `scale_w3`, `scale_w5`, `scale_w6` (default `shore` uses radius `w = 4`, i.e., `W = 9`)

Fixed pilot and non-pilot evaluation row indices are provided in [`data/subsets/`](data/README.md).

---

## License

SHORE source code is released under the [MIT License](LICENSE). Model weights and third-party benchmarks retain their respective upstream terms (see [`data/README.md`](data/README.md)).
