import importlib.util
import unittest

from shore.evaluation import DATA_DIR, load_benchmark, load_subset_indices
from shore.evaluation.runner import run_script_sandboxed


class ReleaseTests(unittest.TestCase):
    def test_evalplus_alignment(self):
        for task, base_size, overlap in [("mbpp", 257, 224), ("humaneval", 164, 164)]:
            base = load_benchmark(task)
            self.assertEqual(len(base), base_size)
            items = load_benchmark(task, "plus")
            ids = {r["question_id"] for r in items}
            self.assertEqual(len(ids), overlap)
            self.assertEqual(
                [r["prompt"] for r in items],
                [r["prompt"] for r in base if r["question_id"] in ids],
            )
            shard = load_benchmark(task, "plus", limit=9, shard_idx=1, num_shards=2)
            self.assertEqual(shard, items[:9][1::2])

    def test_paper_subsets(self):
        spec = importlib.util.spec_from_file_location("make_subsets", DATA_DIR / "subsets" / "make_subsets.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rebuilt = mod.build_subsets()
        for name, indices in rebuilt.items():
            self.assertEqual(load_subset_indices(name), indices, name)
        for task, pilot, compl, total in [
            ("gsm8k", "gsm8k_pilot_330", "gsm8k_ablat_compl_330", 1319),
            ("math500", "math500_pilot_100", "math500_compl_400", 500),
        ]:
            self.assertFalse(set(rebuilt[pilot]) & set(rebuilt[compl]))
            items = load_benchmark(task, subset=compl)
            self.assertEqual([r["benchmark_index"] for r in items], rebuilt[compl])
            self.assertTrue(all(0 <= i < total for i in rebuilt[compl]))
        self.assertEqual(len(set(rebuilt["math500_pilot_100"]) | set(rebuilt["math500_compl_400"])), 500)

    def test_early_exit_is_not_a_pass(self):
        self.assertEqual(run_script_sandboxed("raise SystemExit(0)", 3), (False, "EARLY_EXIT"))
        self.assertEqual(run_script_sandboxed("assert 2 + 2 == 4", 3), (True, "PASS"))
