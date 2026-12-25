# Benchmark Provenance & Fixed Evaluation Subsets

This repository does **not** redistribute third-party benchmark datasets, reference solutions, or test suites. Obtain each benchmark directly from its official upstream source under its respective license:

| Benchmark | Upstream Source | Upstream License | Evaluation Split |
| --- | --- | --- | --- |
| GSM8K (Cobbe et al.) | [openai/grade-school-math](https://github.com/openai/grade-school-math) | MIT | 1,319 test |
| MATH-500 (Lightman et al.) | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Upstream terms | 500 test |
| HumanEval (Chen et al.) | [openai/human-eval](https://github.com/openai/human-eval) | MIT | 164 test |
| MBPP (Austin et al.) | [google-research/google-research (mbpp)](https://github.com/google-research/google-research/tree/master/mbpp) | CC-BY-4.0 | 257 sanitized test |
| EvalPlus (Liu et al.) | [evalplus/evalplus](https://github.com/evalplus/evalplus) | Apache-2.0 | 164 HumanEval+, 224 aligned MBPP+ |
| MGSM-zh (Shi et al.) | [google-research/url-nlp (mgsm)](https://github.com/google-research/url-nlp/tree/main/mgsm) | CC-BY-SA-4.0 | 250 test |
| CMATH (Wei et al.) | [XiaoMi/cmath](https://github.com/XiaoMi/cmath) | CC-BY-4.0 | 300 grade-stratified test (50/grade, Grades 1–6) |

## Fixed Evaluation Subsets (`data/subsets/`)

Each JSON file contains 0-based row indices into the standard GSM8K test split (1,319 rows) or MATH-500 test split (500 rows):

| File | Rows | Selection Rule | Role |
| --- | ---: | --- | --- |
| `gsm8k_pilot_330.json` | 330 | GSM8K rows with `index % 4 == 0` | Pilot slice (constant selection & pilot diagnostics) |
| `math500_pilot_100.json` | 100 | Even MATH-500 rows with `index < 200` | Pilot slice (constant selection & pilot diagnostics) |
| `math500_compl_400.json` | 400 | All 400 MATH-500 rows outside the pilot ("MATH-400") | Non-pilot ablations & sub-term dissections |
| `gsm8k_ablat_compl_330.json` | 330 | Fixed 330-item deterministic sample from the 989 non-pilot GSM8K rows | Non-pilot ablations & SHORE-Fast comparisons |

The pilot and non-pilot index sets are strictly disjoint. Main results evaluate the full benchmarks.
