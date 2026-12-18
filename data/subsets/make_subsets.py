#!/usr/bin/env python3
"""Regenerate or verify the fixed evaluation subsets used in the SHORE paper.

All four subsets are 0-based row indices into the files in `data/`
(`gsm8k_test_1319.jsonl` and `math500_test_500.jsonl`). The selection rules
depend only on row indices and question IDs. They never use model outputs.

- gsm8k_pilot_330:        GSM8K rows with index % 4 == 0 (330 rows).
- math500_pilot_100:      MATH-500 even rows below 200 (100 rows).
- math500_compl_400:      All 400 MATH-500 rows outside the pilot.
- gsm8k_ablat_compl_330:  330 of the 989 non-pilot GSM8K rows, chosen by ranking
                          sha256("ablation_v2:gsm8k_ablat_compl_330:{index}:{question_id}")
                          in ascending hex order and keeping the first 330.

The pilot rows (430 questions) were used only to select the frozen constants.
Ablations use the non-pilot rows. Main results use the full benchmarks.

Usage:
    python data/subsets/make_subsets.py           # check the committed files
    python data/subsets/make_subsets.py --write   # rewrite them
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

SUBSET_DIR = Path(__file__).resolve().parent
DATA_DIR = SUBSET_DIR.parent


def _load_rows(name: str) -> List[dict]:
    with (DATA_DIR / name).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_subsets() -> Dict[str, List[int]]:
    gsm8k = _load_rows("gsm8k_test_1319.jsonl")
    math500 = _load_rows("math500_test_500.jsonl")
    if len(gsm8k) != 1319 or len(math500) != 500:
        raise ValueError("Unexpected benchmark sizes; check data/SHA256SUMS.")

    gsm8k_pilot = list(range(0, len(gsm8k), 4))
    math_pilot = list(range(0, 200, 2))
    math_compl = [i for i in range(len(math500)) if i not in set(math_pilot)]

    pilot_set = set(gsm8k_pilot)
    pool = [i for i in range(len(gsm8k)) if i not in pilot_set]

    def key(i: int) -> str:
        qid = gsm8k[i]["question_id"]
        return hashlib.sha256(f"ablation_v2:gsm8k_ablat_compl_330:{i}:{qid}".encode("utf-8")).hexdigest()

    gsm8k_ablat = sorted(sorted(pool, key=key)[:330])

    subsets = {
        "gsm8k_pilot_330": gsm8k_pilot,
        "math500_pilot_100": math_pilot,
        "math500_compl_400": math_compl,
        "gsm8k_ablat_compl_330": gsm8k_ablat,
    }
    expected = {"gsm8k_pilot_330": 330, "math500_pilot_100": 100, "math500_compl_400": 400, "gsm8k_ablat_compl_330": 330}
    for name, n in expected.items():
        if len(subsets[name]) != n:
            raise AssertionError(f"{name}: expected {n} rows, got {len(subsets[name])}")
    if set(gsm8k_ablat) & pilot_set or set(math_compl) & set(math_pilot):
        raise AssertionError("Non-pilot subsets overlap the pilot slice.")
    return subsets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="Rewrite the subset JSON files.")
    args = parser.parse_args()

    ok = True
    for name, indices in build_subsets().items():
        path = SUBSET_DIR / f"{name}.json"
        if args.write:
            path.write_text(json.dumps(indices) + "\n", encoding="utf-8")
            print(f"wrote {path.name} ({len(indices)} rows)")
            continue
        committed = json.loads(path.read_text(encoding="utf-8"))
        match = committed == indices
        ok &= match
        print(f"{'OK  ' if match else 'FAIL'} {path.name} ({len(indices)} rows)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
