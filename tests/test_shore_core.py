"""Offline unit tests for SHORE core algorithms, Dual-KV caching, Base horizon, and subset indices."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import torch

from shore import (
    HorizonDualCacheProvider,
    ModelBackend,
    PrefixCacheProvider,
    SHORE_ABLATION_SPECS,
    UncommitEventSink,
    base_structural_stop_context,
    create_mock_backend,
    decode_shore,
    make_kv_engine,
    run_shore_ablation,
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
        rebuilt = ModelBackend(
            model=dream_bk.model,
            tokenizer=dream_bk.tokenizer,
            model_family="dream",
            device="cpu",
            mask_id=dream_bk.mask_id,
            eos_id=dream_bk.eos_id,
            eot_id=dream_bk.eot_id,
        )
        self.assertNotIn(42, rebuilt.stop_token_ids)

    def test_proposition_4_dpi_inequality(self) -> None:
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
            for v_name in SHORE_ABLATION_SPECS:
                out = run_shore_ablation(bk, prompt, v_name, canvas_len=32, nfe_budget=8)
                self.assertEqual(out["nfe"], 8)
                self.assertEqual(len(out["gen_ids"]), 32)
                self.assertNotIn(bk.mask_id, out["gen_ids"])
                self.assertEqual(
                    out["reopened_slots"],
                    out["stop_released_slots"] + out["surplus_revised_slots"],
                )

                if SHORE_ABLATION_SPECS[v_name].horizon_mode != "linear_eos_guard":
                    stop_set = set(bk.stop_token_ids)
                    stops = [i for i, t in enumerate(out["gen_ids"]) if t in stop_set]
                    conts = [i for i, t in enumerate(out["gen_ids"]) if t not in stop_set]
                    if stops and conts:
                        self.assertGreater(min(stops), max(conts))

    def test_prompt_dict_and_delta_validation(self) -> None:
        bk = create_mock_backend("dream", device="cpu", seed=13)
        prompt = torch.tensor([[2, 6, 10]], dtype=torch.long)
        out = decode_shore(bk, {"prompt_tensor": prompt}, canvas_len=16, nfe_budget=4, variant="shore_fast")
        self.assertEqual(out["nfe"], 4)
        self.assertEqual(len(out["gen_ids"]), 16)

        empty_prompt = torch.empty((1, 0), dtype=torch.long)
        with self.assertRaises(ValueError):
            decode_shore(bk, empty_prompt, canvas_len=16, nfe_budget=4, variant="shore_fast")

    def test_base_structural_stop_horizon_and_dual_kv_cache(self) -> None:
        for family in ("llada", "dream"):
            bk = create_mock_backend(family, device="cpu", seed=19)
            prompt = torch.tensor([[2, 3, 12, 14, 13]], dtype=torch.long)

            for base_task in ("gsm8k", "math500", "humaneval"):
                with base_structural_stop_context(bk, task=base_task):
                    out_base = decode_shore(bk, prompt, canvas_len=32, nfe_budget=8, variant="shore_fast")
                self.assertEqual(out_base["nfe"], 8)

            with self.assertRaises(ValueError):
                with base_structural_stop_context(bk, task="mbpp"):
                    pass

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
            self.assertNotIn("forward", bk.model.__dict__)

            # Uncommit event must trigger a fresh warm KV pass on next call
            sink_d({"kind": "stop_release", "round": 1, "positions": torch.tensor([0])})
            self.assertTrue(sink_d.dirty)
            prev_warms = prov_d.warm_calls
            x_dummy = torch.full((1, 37), bk.mask_id, dtype=torch.long)
            x_dummy[:, :5] = prompt
            prov_d(bk, x_dummy, 5, 32, capture_attention=False)
            self.assertEqual(prov_d.warm_calls, prev_warms + 1)

            # Attention-requiring variant must fail explicitly if provider disables attention capture
            with self.assertRaises(RuntimeError):
                decode_shore(
                    bk,
                    prompt,
                    canvas_len=32,
                    nfe_budget=4,
                    variant="shore",
                    observation_provider=HorizonDualCacheProvider(
                        eng, P=5, L=32, allow_attention_capture=False
                    ),
                )

    def test_subset_index_files_valid(self) -> None:
        subsets_dir = Path(__file__).resolve().parents[1] / "data" / "subsets"
        expected = {
            "gsm8k_pilot_330.json": (330, 1319),
            "gsm8k_ablat_compl_330.json": (330, 1319),
            "math500_pilot_100.json": (100, 500),
            "math500_compl_400.json": (400, 500),
        }
        loaded = {}
        for fname, (count, bound) in expected.items():
            rows = json.loads((subsets_dir / fname).read_text(encoding="utf-8"))
            self.assertEqual(len(rows), count)
            self.assertTrue(all(isinstance(i, int) and 0 <= i < bound for i in rows))
            self.assertEqual(rows, sorted(set(rows)))
            loaded[fname] = set(rows)

        self.assertTrue(loaded["gsm8k_pilot_330.json"].isdisjoint(loaded["gsm8k_ablat_compl_330.json"]))
        self.assertTrue(loaded["math500_pilot_100.json"].isdisjoint(loaded["math500_compl_400.json"]))
        self.assertEqual(len(loaded["math500_pilot_100.json"] | loaded["math500_compl_400.json"]), 500)


if __name__ == "__main__":
    unittest.main()
