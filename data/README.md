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

These files are third-party materials. Consult the linked upstream projects for their terms and attribution requirements. The SHORE software license applies only to the implementation. The loader preserves the base prompt, original tests and base ordering for matched EvalPlus items.
