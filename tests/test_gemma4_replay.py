"""Checks for silent cache misses and changes invisible in the decoded text."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts"))
from gemma4_replay import compare, measure
sys.path.pop(0)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.fresh = {
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop",
                         "logprobs": {"content": [{"token": "OK", "logprob": -0.01}]}}],
            "usage": {"prompt_tokens": 35, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}},
        }
        self.fork = copy.deepcopy(self.fresh)
        self.fork["usage"]["prompt_tokens_details"]["cached_tokens"] = 20

    def test_equal(self):
        self.assertEqual(compare(self.fresh, self.fork, 20)["changed"], 0)

    def test_changed_score_same_text(self):
        self.fork["choices"][0]["logprobs"]["content"][0]["logprob"] = -0.02
        result = compare(self.fresh, self.fork, 20)
        self.assertEqual(result["changed"], 1)
        self.assertAlmostEqual(result["max_abs"], 0.01)

    def test_unstable_repeat(self):
        changed = copy.deepcopy(self.fork)
        changed["choices"][0]["logprobs"]["content"][0]["logprob"] = -0.1
        ask = Mock(side_effect=[self.fresh, self.fork, self.fresh, changed])
        with self.assertRaisesRegex(ValueError, "unstable"):
            measure(ask, [], "test", 20)

    def test_partial_or_nonfinite_scores(self):
        self.fork["usage"]["completion_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(self.fresh, self.fork, 20)
        self.fork["choices"][0]["logprobs"]["content"][0]["logprob"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compare(self.fresh, self.fork, 20)

    def test_fresh_hit_or_fork_miss(self):
        for a, b in [(20, 20), (0, 0), (0, 16)]:
            with self.subTest(fresh=a, fork=b), self.assertRaisesRegex(ValueError, "cached tokens"):
                self.fresh["usage"]["prompt_tokens_details"]["cached_tokens"] = a
                self.fork["usage"]["prompt_tokens_details"]["cached_tokens"] = b
                compare(self.fresh, self.fork, 20)

    def test_equal_repeats(self):
        ask = Mock(side_effect=[self.fresh, self.fork, self.fresh, self.fork])
        self.assertEqual(measure(ask, [], "checkpoint", 20)["changed"], 0)
        self.assertEqual(ask.call_count, 4)

    def test_answer_or_token_changed(self):
        choice = self.fork["choices"][0]
        choice["message"]["content"] = "NO"
        with self.assertRaisesRegex(ValueError, "answer"):
            compare(self.fresh, self.fork, 20)
        choice["message"]["content"] = "OK"
        choice["logprobs"]["content"][0]["token"] = "NO"
        with self.assertRaisesRegex(ValueError, "token 0"):
            compare(self.fresh, self.fork, 20)

    def test_missing_scores(self):
        for reply in [self.fork, self.fresh]:
            reply["choices"][0]["logprobs"] = None
        with self.assertRaisesRegex(ValueError, "missing"):
            compare(self.fresh, self.fork, 20)


if __name__ == "__main__":
    unittest.main()
