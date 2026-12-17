"""Choice vision.preprocess = hf-bilinear (VISION_PREPROCESS): transformers' Qwen3-VL processors with resample 2.

The size rule (preprocess.hf_target_size) is held to sizes measured from the processors themselves (transformers 5.22.2: an
image, and a clip of 5 sampled frames), the resize (preprocess.aa_resize) to its fixed-point properties, and the generated
programs to the switch: unset, nothing of the option is written; set, the image component resizes with the antialiased
bilinear kernels, the control program writes their precisions into the device header, the geometry function takes the
clip's frame count, and a two-plane build's card declares the processors' frame sampling. The generated geometry, the
precision function and the kernels are run against the same reference in vision/tests (test_geometry, test_resize_hdr)."""
import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:   # the CI python has no numpy: the generators and the reference need it
    np = None

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER))
sys.path.insert(0, str(STARTER / "vision"))

DUMP = ROOT / "fleet/amd-Qwen3.8-27B-Quark-AWQ-MXFP4-loom/safetensors/model.safetensors.json.gz"
ENV = "VISION_PREPROCESS"
# source (width, height) -> processed (width, height)
IMAGES = {(356, 428): (352, 416), (198, 248): (256, 288), (1280, 720): (1280, 704), (61, 97): (224, 352),
          (1920, 1080): (1920, 1088), (3840, 2160): (3840, 2176), (30, 40): (224, 320), (4000, 3000): (4000, 3008),
          (5000, 5000): (4096, 4096)}
CLIPS5 = {(198, 248): (192, 256), (402, 346): (416, 352), (882, 616): (896, 608), (376, 732): (384, 736),
          (458, 530): (448, 544), (984, 522): (992, 512), (1362, 874): (1376, 864), (356, 428): (352, 416)}


class Switch:
    """VISION_PREPROCESS for the length of a with block."""
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = os.environ.get(ENV)
        if self.value is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = self.value

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = self.old


@unittest.skipUnless(np, "numpy")
class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import preprocess as PP
        cls.PP = PP

    def test_sizes_are_the_processors(self):
        for (w, h), want in IMAGES.items():
            self.assertEqual(self.PP.hf_target_size(w, h, 32), want, (w, h))
        for (w, h), want in CLIPS5.items():
            self.assertEqual(self.PP.hf_target_size(w, h, 32, frames=5), want, (w, h))

    def test_token_budget_shrinks_by_the_same_rule(self):
        w, h = self.PP.hf_target_size(4000, 3000, 32, budget_px=4096 * 1024)
        self.assertEqual((w % 32, h % 32), (0, 0))
        self.assertLessEqual(w * h, 4096 * 1024)
        self.assertGreater((w + 32) * (h + 32), 4096 * 1024)
        self.assertEqual(self.PP.hf_target_size(356, 428, 32, budget_px=4096 * 1024), IMAGES[(356, 428)])   # inside the budget: untouched

    def test_same_size_pass_is_the_identity(self):
        xmin, xcnt, ksize, wts, bits = self.PP.aa_weights(37, 37)
        self.assertEqual(bits, 14)
        self.assertEqual([int(v) for v in xmin], list(range(37)))
        self.assertTrue((wts[:, 0] == 1 << 14).all() and (wts[:, 1:] == 0).all())   # each output pixel is its source pixel
        img = np.random.default_rng(3).integers(0, 256, (21, 37, 3)).astype(np.uint8)
        self.assertTrue(np.array_equal(self.PP.aa_resize(img, 37, 21), img))

    def test_weights_of_a_pass_sum_to_one_in_fixed_point(self):
        for n_in, n_out in ((1600, 192), (198, 256), (874, 864), (4096, 32), (33, 4096)):
            xmin, xcnt, ksize, wts, bits = self.PP.aa_weights(n_in, n_out)
            self.assertTrue(14 <= bits <= 22, (n_in, n_out, bits))
            wts = np.asarray(wts).reshape(n_out, -1)
            for o in range(n_out):   # rounding leaves each row within one unit per tap of 2^bits
                self.assertLessEqual(abs(int(wts[o, :xcnt[o]].sum()) - (1 << bits)), int(xcnt[o]), (n_in, n_out, o))
                self.assertTrue(0 <= xmin[o] and xmin[o] + xcnt[o] <= n_in, (n_in, n_out, o))

    def test_flat_image_stays_flat(self):
        img = np.full((90, 130, 3), 201, np.uint8)
        for w, h in ((64, 32), (256, 288), (130, 96)):
            self.assertTrue((self.PP.aa_resize(img, w, h) == 201).all(), (w, h))


@unittest.skipUnless(np, "numpy")
class Programs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import inspect_safetensors as I
        import build_vision as BV
        import encoder as EN
        import gen_component as GC
        import preprocess as PP
        cls.BV, cls.EN, cls.GC, cls.PP = BV, EN, GC, PP
        cls.cfg = I.build_config(I.load_source(str(DUMP)), drop_chat=True)
        cls.c = EN.config_st(cls.cfg["vision"])
        cls.rows = BV.max_tokens(PP.FAMILY[cls.c["family"]])

    def programs(self):
        return self.GC.encoder_program(self.c), self.GC.control_program(self.c, self.c["out_row"], self.rows, 1 << 30, 0)

    def test_unset_writes_nothing_of_the_option(self):
        with Switch(None):
            self.assertFalse(self.EN.hf_preprocess(self.c))
            enc, ctl = self.programs()
        self.assertIn("v_resize_bicubic_h_hdr", enc)
        for text in (enc, ctl):
            self.assertNotIn("bilinear_aa", text)
            self.assertNotIn("vision_aa_precision", text)

    def test_set_resizes_with_the_antialiased_kernels(self):
        with Switch("hf-bilinear"):
            self.assertTrue(self.EN.hf_preprocess(self.c))
            enc, ctl = self.programs()
        for k in ("v_resize_bilinear_aa_h_hdr", "v_resize_bilinear_aa_v_hdr", "v_resize_bilinear_aa_h_hdr2"):
            self.assertIn(f'kernel.def export("{k}")', enc)
        self.assertNotIn("bicubic", enc)
        self.assertIn("func.def @vision_aa_precision(%n_in: i32, %n_out: i32) -> (i32)", ctl)
        self.assertIn("view.store %prec_h, %hdr[8] : i32, view<16xi32>", ctl)
        self.assertIn("view.store %prec_v, %hdr[9] : i32, view<16xi32>", ctl)

    def test_other_values_and_families_stop(self):
        with Switch("hf-bicubic"):
            with self.assertRaises(SystemExit) as e:
                self.EN.hf_preprocess(self.c)
            self.assertIn("STOP", str(e.exception))
        with Switch("hf-bilinear"):
            with self.assertRaises(SystemExit) as e:
                self.EN.hf_preprocess(dict(self.c, family="gemma4v"))
            self.assertIn("qwen3vl_merger", str(e.exception))

    def card(self, value):
        card = {"programs": {"source": {"inputs": [], "libraries": []}}, "services": {"chat": {}},
                "variants": {"gguf": {"services": {"chat": {"parameters": {}, "config": {"llm.card": 1}}}}}}
        with tempfile.TemporaryDirectory() as pkg, Switch(value):
            os.makedirs(os.path.join(pkg, "program"))
            vcfg = dict(self.cfg["vision"], parameter_files=["model.safetensors"])   # build.py names the checkpoint's files
            out = self.BV.write_component(pkg, copy.deepcopy(card), vcfg, self.c)
            ctl = open(os.path.join(pkg, "program", "vision_control.loom")).read()
        return out["variants"]["gguf"]["services"]["chat"]["config"], ctl

    def test_card_declares_the_frame_sampling(self):
        cfg, ctl = self.card("hf-bilinear")
        self.assertEqual(cfg, {"llm.card": 1, "llm.video_sample_fps": 2, "llm.video_min_frames": 4, "llm.video_max_frames": 768})
        self.assertIn("@vision_aa_precision", ctl)
        cfg, ctl = self.card(None)
        self.assertEqual(cfg, {"llm.card": 1})
        self.assertNotIn("@vision_aa_precision", ctl)


if __name__ == "__main__":
    unittest.main()
