# Benchmark provenance

The JSONL files use normalized field names and question IDs. Some files contain reference solutions and executable tests. Keep evaluation records out of training data. Run `sha256sum -c data/SHA256SUMS` from the repository root to check the snapshots.

| Source | Materialized records | Use |
| --- | ---: | --- |
| [GSM8K, Cobbe et al.](https://github.com/openai/grade-school-math) | 1,319 test and 32 development | Math and Base demonstrations |
| [MATH-500, Lightman et al.](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) from [MATH, Hendrycks et al.](https://github.com/hendrycks/math) | 500 | Competition math |
| [HumanEval, Chen et al.](https://github.com/openai/human-eval) | 164 | Original Python tests |
| [MBPP, Austin et al.](https://github.com/google-research/google-research/tree/master/mbpp) | 257 | Sanitized test set |
| [EvalPlus, Liu et al.](https://github.com/evalplus/evalplus) | 164 HumanEval+ and 378 MBPP+ | Extended tests on 164 and 224 matched items |
| [MGSM, Shi et al.](https://github.com/google-research/url-nlp/tree/main/mgsm) | 250 | Chinese translation |
| [CMATH, Wei et al.](https://github.com/jeffhj/CMATH) | 300 | Stratified Chinese subset |

## Fixed evaluation subsets (`data/subsets/`)

Each file lists 0-based row indices into `gsm8k_test_1319.jsonl` or `math500_test_500.jsonl`. The rules use only row indices and question IDs. They never use model outputs.

| File | Rows | Rule | Used for |
| --- | ---: | --- | --- |
| `gsm8k_pilot_330.json` | 330 | GSM8K rows with `index % 4 == 0` | Selecting the frozen constants (pilot) |
| `math500_pilot_100.json` | 100 | Even MATH-500 rows below 200 | Selecting the frozen constants (pilot) |
| `math500_compl_400.json` | 400 | All MATH-500 rows outside the pilot ("MATH-400") | Ablations and repulsion sub-terms |
| `gsm8k_ablat_compl_330.json` | 330 | The 989 non-pilot GSM8K rows ranked by `sha256("ablation_v2:gsm8k_ablat_compl_330:{index}:{question_id}")` in ascending hex order; first 330 kept | Ablations and SHORE-Fast vs. SHORE |

The pilot slice was used only to choose the constants, so ablations run on non-pilot rows. Main results use the full benchmarks. Run `python data/subsets/make_subsets.py` to regenerate all four lists from the benchmark files and compare them with the committed copies. Pass a subset to the evaluator with `--subset`, for example `--subset math500_compl_400`.

These files are third-party materials. Consult the linked upstream projects for their terms and attribution requirements. The SHORE software license applies only to the implementation. The loader preserves the base prompt, original tests and base ordering for matched EvalPlus items.
