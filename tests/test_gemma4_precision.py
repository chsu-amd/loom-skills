"""CPU-only checks for the opt-in Gemma 4 numerical profiles."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock


PROFILE = Path(__file__).resolve().parents[1] / "skills/loom-port-llm/reference/gemma4-precision"
sys.path.insert(0, str(PROFILE))
try:
    import reference
finally:
    sys.path.pop(0)


def fixture():
    """Minimal ABI surface. GPU execution uses a real generated package."""
    blocks = {
        "g_kv_offset": "",
        "g_k_scale_minimum": "",
        "g_penalty_record": "",
        "g_penalty_record_p": "",
        "g_hist_penalize": "",
        "g_head_topk": "%selects = scalar.ori %sampled, %penalized : i1",
        "g_head_select": "%plain_greedy = scalar.andi %greedy, %unpenalized : i1",
        "g_logits_export": ("      %sc_y2 = x\n      %sc_cap = scalar.constant 30.0 : f32\n"
                            "      %sc_v = scf.select %sc_far, %sc_lin, %sc_v0 : f32"),
    }
    src = "target.decl @device\n"
    for key in ("tokens", "spans"):
        src += f"config.decl @llm.{key} : %value: index where [range(%value, 1, 8192)]\n"
    for name, body in blocks.items():
        src += f'kernel.def export("{name}") @{name}() {{\n}} launch() {{\n{body}\n}}\n'
    return src + "command.def @llm_advance() {\n  %gemm = index.cmp uge, %t, %c64 : index\n}\n"


class GemmaPrecision(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "pkg"
        self.out = self.src.parent / "out"
        (self.src / "program").mkdir(parents=True)
        (self.src / "parameter").mkdir()
        self.gguf = self.src / "parameter/test.gguf"
        self.gguf.write_bytes(b"fake weights")
        self.cfg = dict(reference.SHAPE, gguf="test.gguf")
        self.card = {
            "variants": {"gguf": {"services": {"chat": {
                "config": {"llm.card": True},
                "parameters": {"model": {"files": [{"path": "parameter/test.gguf", "format": "gguf"}]}},
                "tokenizers": {"text": "tokenizer.json"},
            }}}},
            "programs": {"source": {"libraries": ["program/llm.loom"]}},
            "presets": {"chat": {"variant": "gguf", "programs": "source", "execution": {
                "prefill_capacity": 1024, "context_capacity": 53248, "rows": 4,
            }}},
        }
        for filename, data in (("model.json", self.card), ("llm_config.json", self.cfg)):
            (self.src / filename).write_text(json.dumps(data), encoding="utf-8")
        (self.src / "program/llm.loom").write_text(fixture(), encoding="utf-8")
        for name in ("prepare", "control", "storage", "service"):
            (self.src / f"program/{name}.loom").write_text(name, encoding="utf-8")
        for name in ("weights.loom", "tokenizer.json"):
            (self.src / name).write_text(name, encoding="utf-8")

    def test_replay_preserves_program_and_original(self):
        digest = hashlib.sha256(self.gguf.read_bytes()).hexdigest()
        with mock.patch.object(reference, "WEIGHT_SHA", digest):
            reference.build(self.src, self.out, "replay")
        model = json.loads((self.out / "model.json").read_text())
        execution = model["presets"]["chat"]["execution"]
        self.assertEqual(execution["prefill_capacity"], 32)
        self.assertEqual(execution["context_capacity"], 53248)
        self.assertEqual(execution["gemma4_replay_stride"], 2)
        self.assertEqual(execution["prefix_cache_capacity"], 0)
        self.assertEqual(json.loads((self.src / "model.json").read_text()), self.card)
        self.assertEqual((self.out / "program/llm.loom").read_text(), fixture())
        self.assertTrue((self.out / "parameter/test.gguf").samefile(self.gguf))

    def test_cpu_uses_one_cap_and_all_layers(self):
        src = reference.generate(fixture())
        self.assertNotIn("gemma4_softcap", src)
        self.assertEqual(src.count("func.call @gemma4_tanhf(%sc_y)"), 1)
        self.assertIn("%sc_far, %sc_lin", src)
        self.assertIn("%plain_greedy = scalar.constant false", src)
        self.assertIn("%selects = scalar.constant true", src)
        self.assertEqual(src.count("kernel.launch @g_logits_export["), 1)
        layers = re.findall(r"command.launch @gemma4_layer_(\w+)\[%layer(\d+)", src)
        self.assertEqual([int(n) for _, n in layers], list(range(48)))
        self.assertEqual([int(n) for name, n in layers if name.startswith("global")], list(range(5, 48, 6)))
        self.assertEqual(sum("_v6" in name for name, _ in layers), 20)
        self.assertEqual(sum("_d6" in name for name, _ in layers), 24)
        self.assertIn("@gemma4_attention_f32", src)
        self.assertIn("@gemma4_quantize_q8k", src)

    def test_cpu_limits(self):
        reference.checked_card(self.cfg, self.card, "cpu")
        preset = self.card["presets"]["chat"]["execution"]
        self.assertEqual((preset["prefill_capacity"], preset["context_capacity"]), (512, 4096))
        self.assertTrue(self.card["variants"]["gguf"]["services"]["chat"]["config"]["llm.logprobs"])

    def test_fail_closed_on_mismatched_abi(self):
        for marker in ("g_logits_export", "g_kv_offset", "g_head_select", "%plain_greedy", "%sc_cap"):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                reference.generate(fixture().replace(marker, "other"))

    def test_wrong_gguf(self):
        with self.assertRaisesRegex(ValueError, "hash"):
            reference.build(self.src, self.out, "cpu")
        self.assertFalse(self.out.exists())

    def test_reject_rebuild_or_different_geometry(self):
        for options in ({"draft": "dflash"}, {"kv_heads_global": 2}, {"layers": 32},
                        {"gguf": "../test.gguf"}, {"reference_profile": {}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                reference.checked_card(dict(self.cfg, **options), self.card, "cpu")

    def test_no_overwrite(self):
        for bad in (self.src, self.src / "nested", self.src.parent):
            with self.assertRaises(ValueError):
                reference.build(self.src, bad, "replay")


if __name__ == "__main__":
    unittest.main()
