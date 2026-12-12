"""Unit tests for SHORE core algorithms, Dual-KV caching, Base horizon, and evaluators."""

from __future__ import annotations

import unittest

import torch

from shore import (
    HorizonDualCacheProvider,
    PrefixCacheProvider,
    SHORE_ABLATION_SPECS,
    UncommitEventSink,
    base_structural_stop_context,
    create_mock_backend,
    decode_shore,
    make_kv_engine,
    run_shore_ablation,
)
from shore.evaluation import (
    build_base_fewshot_prompt,
    build_prompt,
    evaluate_prediction,
    load_benchmark,
)
from shore.repulsion import readout_aligned_footprint


class TestSHORECore(unittest.TestCase):
    def test_delta_alignment_and_special_token_hygiene(self) -> None:
        llada_bk = create_mock_backend("llada", device="cpu", seed=7)
        dream_bk = create_mock_backend("dream", device="cpu", seed=7)
        self.assertEqual(llada_bk.delta, 0)
        self.assertEqual(dream_bk.delta, 1)

        raw = torch.arange(2 * 6 * 8, dtype=torch.float32).view(2, 6, 8)
        self.assertTrue(torch.equal(llada_bk.align_raw_logits(raw), raw))
        aligned_dream = dream_bk.align_raw_logits(raw)
        self.assertTrue(torch.equal(aligned_dream[:, 1:], raw[:, :-1]))

        # Literal `</s>` in HTML/code must not be registered as a stop token unless special in tokenizer
        dream_bk.tokenizer._tok_to_id["</s>"] = 42
        dream_bk.tokenizer._id_to_tok[42] = "</s>"
        rebuilt = create_mock_backend("dream", device="cpu", seed=7)
        self.assertNotIn(42, rebuilt.stop_token_ids)

    def test_proposition_1_dpi_inequality(self) -> None:
        g = torch.Generator().manual_seed(1234)
        L = 32
        for _ in range(200):
            q = torch.rand((2, L), generator=g, dtype=torch.float32)
            q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
            bc_q = float(torch.dot(q[0].sqrt(), q[1].sqrt()).item())

            phi_d0 = readout_aligned_footprint(q, delta=0)
            bc_d0 = float(torch.dot(phi_d0[0].sqrt(), phi_d0[1].sqrt()).item())
            self.assertAlmostEqual(bc_d0, bc_q, places=6)

            phi_d1 = readout_aligned_footprint(q, delta=1)
            self.assertAlmostEqual(float(phi_d1[0].sum().item()), 1.0, places=5)
            self.assertAlmostEqual(float(phi_d1[1].sum().item()), 1.0, places=5)
            bc_d1 = float(torch.dot(phi_d1[0].sqrt(), phi_d1[1].sqrt()).item())
            self.assertGreaterEqual(bc_d1 + 1e-6, bc_q)

    def test_fixed_nfe_and_single_cut_across_variants(self) -> None:
        for family in ("llada", "dream"):
            bk = create_mock_backend(family, device="cpu", seed=11)
            prompt = torch.tensor([[2, 6, 10, 18, 19, 20]], dtype=torch.long)
            for v_name in (
                "shore",
                "shore_fast",
                "shore_core",
                "lat_000",
                "lat_100",
                "lat_010",
                "lat_001",
                "lat_110",
                "lat_101",
                "lat_011",
                "lat_111",
                "hard_map",
                "naive_horizon",
                "scale_w2",
            ):
                out = run_shore_ablation(bk, prompt, v_name, canvas_len=32, nfe_budget=8)
                self.assertEqual(out["nfe"], 8)
                self.assertEqual(len(out["gen_ids"]), 32)
                self.assertNotIn(bk.mask_id, out["gen_ids"])

                if SHORE_ABLATION_SPECS[v_name].horizon_mode != "linear_eos_guard":
                    stop_set = set(bk.stop_token_ids)
                    stops = [i for i, t in enumerate(out["gen_ids"]) if t in stop_set]
                    conts = [i for i, t in enumerate(out["gen_ids"]) if t not in stop_set]
                    if stops and conts:
                        self.assertGreater(min(stops), max(conts))

    def test_base_structural_stop_horizon_and_dual_kv_cache(self) -> None:
        for family in ("llada", "dream"):
            bk = create_mock_backend(family, device="cpu", seed=19)
            prompt = torch.tensor([[2, 3, 12, 14, 13]], dtype=torch.long)

            with base_structural_stop_context(bk, task="gsm8k"):
                out_base = decode_shore(bk, prompt, canvas_len=32, nfe_budget=8, variant="shore_fast")
            self.assertEqual(out_base["nfe"], 8)

            eng = make_kv_engine(bk)
            sink_p = UncommitEventSink()
            prov_p = PrefixCacheProvider(eng, P=5, L=32, sink=sink_p, allow_attention_capture=True)
            out_pref = decode_shore(
                bk,
                prompt,
                canvas_len=32,
                nfe_budget=8,
                variant="shore",
                observation_provider=prov_p,
                event_sink=sink_p,
            )
            self.assertEqual(out_pref["nfe"], 8)
            self.assertEqual(len(out_pref["gen_ids"]), 32)
            self.assertGreaterEqual(prov_p.warm_calls, 1)
            self.assertGreaterEqual(prov_p.inc_calls, 1)

            sink_d = UncommitEventSink()
            prov_d = HorizonDualCacheProvider(eng, P=5, L=32, sink=sink_d, allow_attention_capture=False)
            out_dual = decode_shore(
                bk,
                prompt,
                canvas_len=32,
                nfe_budget=8,
                variant="shore_fast",
                observation_provider=prov_d,
                event_sink=sink_d,
            )
            self.assertEqual(out_dual["nfe"], 8)
            self.assertLessEqual(prov_d.total_canvas_query_rows, 8 * 32)

    def test_datasets_and_evaluators_gold_pass(self) -> None:
        bk = create_mock_backend("llada", device="cpu")
        for task, split, gold_fn in (
            ("gsm8k", "test", lambda r: r["gold_solution"]),
            ("math500", "test", lambda r: r["solution"]),
            ("humaneval", "test", lambda r: r["canonical_solution"]),
            ("mbpp", "sanitized", lambda r: "```python\n" + r["code"] + "\n```"),
            ("mgsm_zh", "test", lambda r: f"因此答案是 \\boxed{{{r.get('answer', r['gold'])}}}。"),
            ("cmath", "test", lambda r: f"所以最终答案为 \\boxed{{{r.get('answer', r['gold'])}}}。"),
        ):
            rows = load_benchmark(task, split, limit=3)
            self.assertEqual(len(rows), 3)
            for row in rows:
                pspec = build_prompt(task, row, bk.tokenizer, "llada")
                self.assertGreater(len(pspec.prompt_ids), 0)
                if task in ("gsm8k", "math500", "humaneval", "mbpp"):
                    bspec = build_base_fewshot_prompt(task, row, bk.tokenizer, "llada")
                    self.assertGreater(len(bspec.prompt_ids), 0)
                ev = evaluate_prediction(task, row, gold_fn(row))
                self.assertTrue(ev["correct"], f"Failed gold check on {task}:{split}: {ev}")


if __name__ == "__main__":
    unittest.main()
