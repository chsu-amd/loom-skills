"""MiniCPM5 routing bounds and exact Jinja tool-call spellings."""
import importlib.util
import json
from pathlib import Path
import unittest


STARTER = Path(__file__).resolve().parents[1] / "skills/loom-port-llm/starter"


def load(name):
    spec = importlib.util.spec_from_file_location(name, STARTER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MiniCPM5(unittest.TestCase):
    def test_large_router_is_shape_specific(self):
        moe = load("gen_moe")
        shape = [2048, 160, 16, 2, True, True, "f32"]
        for router in (moe.route_decode, moe.route_prefill):
            self.assertTrue(router(*shape))
            for index, value in enumerate((4096, 128, 17, 1, False, False, "f16")):
                other = shape.copy()
                other[index] = value
                with self.subTest(router=router.__name__, shape=other):
                    with self.assertRaisesRegex(ValueError, "unsupported router shape"):
                        router(*other)
        moe.check_router_shape(2048, 128, 8, 1, False, False, "f16")

    def test_minicpm_history(self):
        probe = load("chat_probe")
        chat = {"call_format": "minicpm_xml"}
        values = {"city": "台北", "body": "a<&\nb", "ok": True, "obj": {"items": [1, None]}}
        expected = ('<function name="lookup"><param name="city">台北</param>'
                    '<param name="body"><![CDATA[a<&\nb]]></param><param name="ok">True</param>'
                    '<param name="obj">{\'items\': [1, None]}</param></function>')
        for args in (values, json.dumps(values)):
            self.assertEqual(probe.render_call(chat, {"name": "lookup", "arguments": args}), expected)
        self.assertEqual(probe.render_call(chat, {"name": "ping", "arguments": {}}),
                         '<function name="ping"></function>')
