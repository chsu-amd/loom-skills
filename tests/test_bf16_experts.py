"""BF16 routed-expert layouts and generated decode and prefill paths."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

STARTER = Path(__file__).resolve().parents[1] / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER))
import formats  # noqa: E402
import gen_gemm  # noqa: E402
import gen_moe  # noqa: E402


class BF16Experts(unittest.TestCase):
    def test_matrix_stride(self):
        self.assertEqual(gen_moe.FMT["bf16"], formats.FMT["bf16"])
        self.assertEqual(gen_moe.SB["bf16"], formats.SB["bf16"])
        for k in (512, 2048):
            self.assertEqual(gen_moe.row_bytes("bf16", k), k * 2)

    def test_decode(self):
        for fold in ("0", "1"):
            with patch.dict(os.environ, MOE_FOLD=fold):
                for mode, k, n, count in (("gu", 2048, 512, 2), ("dn", 512, 2048, 1)):
                    src = gen_moe.expert_mv("bf16", k, n, 160, 16, 4, mode)
                    self.assertEqual(src.count("func.call @g_bf16_values("), count)
                    self.assertNotIn("@g_bf16_dot", src)
                    self.assertIn(f"%expert_bytes = index.constant {2 * k * n} : offset", src)

    def test_mixed_gate_up(self):
        src = gen_moe.expert_mv("q4_k+bf16", 2048, 512, 160, 16, 4, "gu")
        self.assertIn("@g_bf16_values(%w2, %o_u, %within_u)", src)
        self.assertIn("%row_bytes_u = index.constant 4096 : offset", src)

    def test_grouped_prefill(self):
        with patch.dict(os.environ, LOOM_RDNA4="1"):
            for mode, n, k in (("swiglu", 512, 2048), ("store", 2048, 512)):
                src = gen_moe.grouped_gemm("bf16", mode, n, k, 160, 16, gen_gemm.gemm)
                self.assertIn("_rdna4", src)
                self.assertIn("view<16xbf16>", src)
                self.assertIn("vector.extf", src)
                self.assertIn("vector.fptrunc", src)

    @unittest.skipUnless(importlib.util.find_spec("gguf"), "requires gguf")
    def test_minicpm5_routing_metadata(self):
        import gguf
        import numpy as np

        # The converter may omit the gating key. An explicit GGUF value wins.
        with tempfile.TemporaryDirectory() as work:
            src, dst = Path(work) / "test.gguf", Path(work) / "cfg.json"
            for gating in (None, 1):
                w = gguf.GGUFWriter(src, "minicpm5_moe")
                for key, value in {"embedding_length": 32, "feed_forward_length": 32, "block_count": 1,
                                   "attention.head_count": 1, "attention.head_count_kv": 1, "context_length": 64,
                                   "expert_count": 2, "expert_used_count": 1, "expert_feed_forward_length": 32}.items():
                    w.add_uint32("minicpm5_moe." + key, value)
                if gating is not None:
                    w.add_uint32("minicpm5_moe.expert_gating_func", gating)
                w.add_tensor("token_embd.weight", np.zeros((8, 32), np.float32))
                w.add_tensor("blk.0.attn_q.weight", np.zeros((32, 32), np.float32))
                for part in ("gate", "up", "down"):
                    w.add_tensor(f"blk.0.ffn_{part}_exps.weight", np.zeros((2, 32, 32), np.uint16),
                                 raw_dtype=gguf.GGMLQuantizationType.BF16)
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                log = subprocess.check_output([sys.executable, STARTER / "inspect_gguf.py", src, dst], text=True)
                self.assertNotIn("no kernels for", log)
                moe = json.loads(dst.read_text())["moe"]
                self.assertEqual(moe["gating"], 2 if gating is None else gating)
                self.assertTrue(moe["norm_weights"])
