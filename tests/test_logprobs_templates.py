"""Token log probabilities for loom-serve (LOGITS.md): what the starter's host programs must keep true without the Loom tools.

The feature lives inside the `// logits:begin ... // logits:end` blocks of the templates, so the build that drops the logits readback
(choice feature.logits_export off) and the campaign tools that compare programs without those blocks (fleet/final_pass.py) see it go
with the rest."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
sys.path.insert(0, str(ROOT / "fleet"))
STRIP = r"(?s)\n?[ ]*// logits:begin\n.*?// logits:end\n"   # build.py, LLM_LOGITS=0


def template(name):
    return (STARTER / "templates" / f"{name}.loom").read_text(encoding="utf-8")


class LogprobsTemplateTests(unittest.TestCase):
    def test_blocks_are_balanced_and_carry_the_whole_feature(self):
        import final_pass
        for name in ("prepare", "control", "storage", "service"):
            text = template(name)
            self.assertEqual(text.count("// logits:begin\n"), text.count("// logits:end\n"), name)
            for stripped in (re.sub(STRIP, "\n", text), final_pass.strip_logits(text)):
                for word in ("logits:", "logprobs", "logits_epoch", "LOGPROBS_PLAIN", "LOGIT_VOCAB", "%report"):
                    self.assertNotIn(word, stripped, (name, word))

    def test_build_strips_every_program_that_has_blocks(self):
        build = (STARTER / "build.py").read_text(encoding="utf-8")
        names = re.search(r'if name in \(([^)]*)\) and os\.environ\.get\("LLM_LOGITS", "1"\) == "0"', build).group(1)
        stripped = set(re.findall(r'"(\w+)"', names))
        for name in ("prepare", "control", "storage", "service"):
            if "// logits:begin" in template(name):
                self.assertIn(name, stripped)

    def test_one_definition_of_the_card_key(self):
        texts = {name: template(name) for name in ("prepare", "control", "storage", "service")}
        self.assertEqual(sum(t.count("config.def @llm.logprobs") for t in texts.values()), 1)
        self.assertIn("config.def @llm.logprobs = false : i1", texts["prepare"])
        self.assertIn("config.decl @llm.logprobs : i1", texts["control"])
        self.assertNotIn("llm.logits", texts["service"])   # tests/test_logits_fold.py: the service program reads no card key

    def test_role_is_exported_under_the_service_names(self):
        service = template("service")
        signature = "(%control_state: buffer, %plan: buffer, %count: i32, %ordinary: buffer, %records: buffer) -> (buffer)"
        for name in ("func.decl @logits_epoch", "func.def public @text_logits_epoch", "func.def public @text_logits_epoch_v1"):
            self.assertIn(name + signature, service)
        self.assertIn("func.def public @logits_epoch" + signature, template("control"))

    def test_draft_patch_counts_the_sampling_headers(self):
        """draft/build_draft.py moves every 640-byte control header literal of control.loom and asserts how many it found."""
        draft = (STARTER / "draft/build_draft.py").read_text(encoding="utf-8")
        expected = int(re.search(r'n = text\.count\("index\.constant 640 : offset"\).*\n\s+assert n == (\d+), n', draft).group(1))
        control = template("control")
        self.assertEqual(control.count("index.constant 640 : offset"), expected)
        # gen_ple.py / ple_stream.py move the header by replacing these exact lines
        role = control[control.index("func.def public @logits_epoch("):]
        self.assertIn("\n  %sampling_header = index.constant 640 : offset\n", role[:role.index("\n}\n")])

    def test_resize_keeps_the_logits_region(self):
        """loom-serve refuses a resize that changes allocation 5; draft/build_draft.py finds the storage call by its line alone."""
        control = template("control")
        call = "  %allocations, %views, %origins, %draft, %geometry = func.call @llm_storage(%maximum, %span_capacity, %context, %pool, %rows, %pins) :"
        self.assertEqual(control.count(call), 1)
        role = control[control.index("func.def public @resize_state("):]
        role = role[:role.index("\n}\n")]
        after = role[role.index(call):]
        self.assertRegex(after, r"(?s)\A[^\n]*\n  // logits:begin\n.*view\.store %report_resize_total, %report_resize_records\[5, 0\].*// logits:end\n  func\.return %state,")
        draft = (STARTER / "draft/build_draft.py").read_text(encoding="utf-8")
        self.assertNotIn("(buffer, buffer, buffer, buffer, buffer)\\n  func.return %state,", draft)

    def test_default_card_does_not_ask(self):
        build = (STARTER / "build.py").read_text(encoding="utf-8")
        self.assertIn('{"llm.logits": bool(a.logprobs)}', build)
        self.assertIn('**({"llm.logprobs": True} if a.logprobs else {})', build)
        self.assertIn('ap.add_argument("--logprobs", action="store_true"', build)


if __name__ == "__main__":
    unittest.main()
