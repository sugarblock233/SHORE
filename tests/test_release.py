import unittest

from shore.evaluation import load_benchmark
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

    def test_early_exit_is_not_a_pass(self):
        self.assertEqual(run_script_sandboxed("raise SystemExit(0)", 3), (False, "EARLY_EXIT"))
        self.assertEqual(run_script_sandboxed("assert 2 + 2 == 4", 3), (True, "PASS"))
