# SHORE: Parallel Decoding of Masked Diffusion LLMs under Spatial Uncertainty

Official PyTorch implementation of **SHORE** (**S**patial **H**orizon, **O**rdering, and **RE**pulsion), a training-free parallel decoder for masked diffusion large language models (dLLMs).

---

## Overview

Masked diffusion LLMs such as **LLaDA-8B** (`delta = 0`) and **Dream-7B** (`delta = 1`) generate text in parallel under a fixed forward-pass budget `B`, introducing spatial uncertainty at two coupled scales:

1. **Global Boundary Horizon (`shore/horizon.py`)**: Estimates an `O(L)` online change-point posterior over the end-of-sequence cut `h` from slot-wise stop probabilities, separating active content from tail padding, scaling per-pass commit quotas by wavefront entropy, and revising premature stops or seam commits strictly within the `B`-pass budget.
2. **Wavefront Ordering & Readout-Aligned Repulsion (`shore/repulsion.py`)**: Advances an active candidate wavefront with certainty escape, aligns `W = 9` token probability footprints to each backbone's readout coordinate (`delta in {0, 1}`), and combines Bhattacharyya overlap, local dilation, 2-slot lexical anti-stutter, and optional last-layer attention coupling (`SHORE` vs. attention-free `SHORE-Fast`).
3. **Horizon-Guided Active-Band Dual KV Caching (`shore/kv_cache.py`)**: Freezes both committed left prefixes and horizon-padded `<eos>` tails, running Transformer layers and `lm_head` only across the active frontier band.
4. **Base Model Structural Stop Horizon (`shore/base_horizon.py`)**: Feeds non-EOS structural stop evidence (sustained multi-newline tails and few-shot rollover delimiters) into the unchanged change-point horizon for unaligned Base checkpoints.

All experiments share **one frozen set of hyperparameters (`W = 9`)** across models, canvas lengths, languages, and budgets.

---

## Repository Structure

```text
SHORE/
├── shore/
│   ├── config.py          # Frozen W=9 hyperparameters & {H, O, R} ablation specs
│   ├── backend.py         # Unified frozen BF16 wrapper for LLaDA (delta=0) & Dream (delta=1)
│   ├── horizon.py         # O(L) online change-point horizon posterior (Section 3.1)
│   ├── repulsion.py       # Wavefront bonus & readout-aligned repulsion (Section 3.2)
│   ├── sampler.py         # Fixed-budget SHORE parallel decoding loop (Algorithm 1)
│   ├── base_horizon.py    # Structural stop horizon for Base dLLMs
│   ├── kv_cache.py        # Prefix-KV & Horizon Active-Band Dual-KV engines
│   └── evaluation/        # Offline JSONL loaders, prompt builders & AST/sandbox evaluators
├── data/                  # Materialized GSM8K, MATH-500, MBPP(+), HumanEval(+), MGSM-zh, CMATH
│   └── subsets/           # Fixed pilot and non-pilot row indices + regeneration script
├── generate.py            # Single-prompt generation CLI
├── evaluate.py            # Benchmark & ablation evaluation CLI
├── benchmark_kv.py        # CUDA latency & accuracy profiler for Dual-KV caching
└── tests/
    ├── test_release.py    # EvalPlus subset alignment & sandbox early-exit tests
    └── test_shore_core.py # Offline unit tests (invariants, DPI, Dual-KV, evaluators)
```

---

## Installation

Use Linux with Python 3.10 or newer. Offline tests were run with PyTorch 2.5.1 and Transformers 4.46.3. Real model runs require the checkpoint and sufficient GPU memory. Review checkpoint code before loading models that use `trust_remote_code`.

```bash
git clone https://github.com/sugarblock233/SHORE.git
cd SHORE
python -m pip install -e .
sha256sum -c data/SHA256SUMS
```

For an offline smoke test, use a mock model. Mock output only checks the execution path.

```bash
python generate.py --mock --prompt 'What is 2 + 2?' --steps 4 --canvas-len 16
python -m unittest discover -s tests -v
```

---

## Quick Start

### 1. Single-Prompt Generation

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
```

You can override HuggingFace Hub IDs via `--model-path /path/to/checkpoint` or environment variables (`LLADA_MODEL_PATH`, `DREAM_MODEL_PATH`, `LLADA_BASE_MODEL_PATH`, `DREAM_BASE_MODEL_PATH`).

### 2. Python API

```python
import torch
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

---

## Evaluation

**Run code evaluation in an isolated, disposable Linux environment without credentials, network access or writable host mounts.** HumanEval and MBPP execute generated Python. The child process limits CPU time, address space and output file size. These limits alone cannot prevent access to files or the network. The wall time limits are 10 seconds for original tests and 25 seconds for extended tests.

For original scores, run MBPP with `--split sanitized` (257 tasks) or HumanEval with `--split test` (164). For EvalPlus, `--split plus` selects the aligned subset before applying limits or sharding. MBPP+ uses 224 of the 378 extended tasks and HumanEval+ uses all 164. Each candidate must pass the original tests before the extended tests run. The JSON summary reports both scores on that same subset. See [benchmark provenance](data/README.md).

### Main Benchmarks & Zero-Tuning Chinese Generalization (`evaluate.py`)

```bash
# GSM8K (L=256, B=64) on Dream-v0-Instruct-7B
python evaluate.py --model dream --task gsm8k --canvas-len 256 --steps 64 --variant shore --output outputs/dream_gsm8k.jsonl

# MATH-500 (L=512, B=64) and Long-Canvas Scaling (L=1024, B=64)
python evaluate.py --model llada --task math500 --canvas-len 512 --steps 64 --variant shore
python evaluate.py --model llada --task math500 --canvas-len 1024 --steps 64 --variant shore

# Original code-generation tasks
python evaluate.py --model llada --task mbpp --split sanitized --steps 64 --variant shore
python evaluate.py --model dream --task humaneval --split test --steps 64 --variant shore

# Aligned EvalPlus subsets
python evaluate.py --model dream --task humaneval --split plus --canvas-len 512 --steps 64 --variant shore
python evaluate.py --model llada --task mbpp --split plus --canvas-len 512 --steps 64 --variant shore

# Zero-Tuning Chinese Math (MGSM-zh & CMATH, L=256, B=64)
python evaluate.py --model dream --task mgsm_zh --canvas-len 256 --steps 64 --variant shore
python evaluate.py --model llada --task cmath --canvas-len 256 --steps 64 --variant shore
```

### `{H, O, R}` Factorial & Sub-Term Ablations

Pass any variant key in `shore/config.py` to `--variant`:
- **Named variants**: `shore`, `shore_fast`, `shore_core`
- **`2^3` `{H, O, R}` lattice**: `lat_000`, `lat_100`, `lat_010`, `lat_001`, `lat_110`, `lat_101`, `lat_011`, `lat_111`
- **Repulsion sub-terms**: `sub_stutter_only`, `sub_attn_only`, `sub_kernel_only`, `sub_bc_only`, `sub_no_bc`
- **Horizon & scale sensitivity**: `hard_map`, `naive_horizon`, `no_revision`, `scale_w1` .. `scale_w6`

The paper selected its frozen constants on a fixed pilot slice and runs ablations on non-pilot rows. Main results use the full benchmarks. The four index lists and the script that regenerates them are in [`data/subsets/`](data/README.md#fixed-evaluation-subsets-datasubsets). Use `--subset` to evaluate the same rows:

```bash
# Repulsion sub-terms on MATH-400 (Table 3), here the aligned-footprint-only arm
python evaluate.py --model llada --task math500 --canvas-len 512 --steps 64 --variant sub_bc_only --subset math500_compl_400

# Non-pilot GSM8K ablation rows (N=330)
python evaluate.py --model dream --task gsm8k --canvas-len 256 --steps 64 --variant shore_fast --subset gsm8k_ablat_compl_330

# Check that the committed lists match the selection rules
python data/subsets/make_subsets.py
```

### Unaligned Base Checkpoints (`LLaDA-8B-Base` & `Dream-v0-Base-7B`)

For single-prompt generation, use `generate.py --base --base-task humaneval` for HumanEval-style completions. The default stop cues are for GSM8K. The evaluation CLI selects cues from `--task`. The examples below run the requested split. The paper's Base math experiments used pilot subsets.

```bash
python evaluate.py --model dream --mode base --task gsm8k --canvas-len 256 --steps 64 --variant shore
python evaluate.py --model llada --mode base --task humaneval --split plus --canvas-len 512 --steps 64 --variant shore_fast
```

### Active-Band Dual-KV Caching Latency Profiling (`benchmark_kv.py`)

This script measures per-variant median latency. The paper reports ratios of mean latencies over matched runs.

```bash
python benchmark_kv.py --model dream --task math500 --canvas-len 512 --steps 64 --limit 64 --output outputs/kv_dream_math500.json
```

---

## License

SHORE source code is released under the [MIT License](LICENSE). Model weights and [benchmark data](data/README.md) retain their respective upstream terms.
