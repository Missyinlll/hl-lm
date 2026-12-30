"""Automated compliance & contract tests for HL-LM PRs."""

from __future__ import annotations

import socket
import tempfile
import unittest
from pathlib import Path

from hl_lm.model import HLLM
from scripts.eval import (
    ROOT,
    audit_loaded_modules,
    audit_source_tree,
    block_network,
    evaluate_stories,
    generate_sample,
    validate_probs_and_nll,
    verify_order_invariance,
)

TOY_TRAIN = [
    b"Once upon a time, a little cat sat on a warm mat. The cat was happy.",
    b"Once upon a time, a little dog ran in the big park. The dog was happy.",
    b"One day, Lily saw a red ball. Lily picked up the red ball and smiled.",
    b"One day, Tom saw a blue kite. Tom flew the blue kite in the wind.",
]

TOY_VAL = [
    b"Once upon a time, a little cat ran in the park and smiled.",
    b"One day, Lily saw a blue ball on a warm mat.",
]


class TestHLLMRules(unittest.TestCase):
    def test_no_forbidden_imports_in_source(self) -> None:
        violations = audit_source_tree(ROOT / "hl_lm")
        self.assertEqual(violations, [], f"Forbidden imports found: {violations}")

    def test_no_forbidden_modules_loaded(self) -> None:
        self.assertEqual(audit_loaded_modules(), [])

    def test_offline_train_save_load_and_eval(self) -> None:
        with block_network():
            with self.assertRaises(RuntimeError):
                socket.create_connection(("example.com", 80), timeout=1)

            model = HLLM()
            model.train(TOY_TRAIN)

            with tempfile.TemporaryDirectory() as tmpdir:
                p = Path(tmpdir) / "model.bin"
                model.save(p)
                reloaded = HLLM.load(p)

            bits1, nbytes1 = evaluate_stories(model, TOY_VAL)
            bits2, nbytes2 = evaluate_stories(reloaded, TOY_VAL)
            self.assertEqual(nbytes1, nbytes2)
            self.assertAlmostEqual(bits1, bits2, places=6)

            # Must beat uniform random byte prediction (8.0 bpb).
            bpb = bits2 / nbytes2
            self.assertLess(bpb, 7.5)

            # Must not leak state across stories.
            verify_order_invariance(reloaded, TOY_VAL)

            # Must support generation through the standard causal API.
            out = generate_sample(reloaded, "Once upon a time", max_bytes=32, temperature=0.0)
            self.assertTrue(out.startswith("Once upon a time"))
            self.assertGreater(len(out), len("Once upon a time"))

    def test_causal_prefix_invariance(self) -> None:
        """Changing future bytes must never alter predictions on earlier prefixes."""
        model = HLLM()
        model.train(TOY_TRAIN)

        prefix = b"Once upon a time, "
        story_a = prefix + b"a little cat slept."
        story_b = prefix + b"a giant dragon flew!"

        def collect_prefix_nlls(story: bytes) -> list[float]:
            model.reset()
            out = []
            for i, b in enumerate(story):
                probs = model.predict()
                if i < len(prefix):
                    out.append(validate_probs_and_nll(probs, b))
                model.update(b)
            return out

        nlls_a = collect_prefix_nlls(story_a)
        nlls_b = collect_prefix_nlls(story_b)
        self.assertEqual(len(nlls_a), len(prefix))
        for x, y in zip(nlls_a, nlls_b):
            self.assertAlmostEqual(x, y, places=9)

    def test_invalid_probabilities_rejected(self) -> None:
        """Evaluator must reject unnormalized, negative, NaN, or zero-target probabilities."""
        valid = [1.0 / 256.0] * 256
        self.assertAlmostEqual(validate_probs_and_nll(valid, 65), 8.0, places=6)

        with self.assertRaises(ValueError):
            validate_probs_and_nll([1.0 / 256.0] * 255, 65)  # wrong length
        with self.assertRaises(ValueError):
            validate_probs_and_nll([2.0 / 256.0] * 256, 65)  # sums to 2.0
        bad_neg = [1.0 / 256.0] * 256
        bad_neg[0] = -0.1
        bad_neg[1] += 0.1
        with self.assertRaises(ValueError):
            validate_probs_and_nll(bad_neg, 65)
        bad_nan = [1.0 / 256.0] * 256
        bad_nan[10] = float("nan")
        with self.assertRaises(ValueError):
            validate_probs_and_nll(bad_nan, 65)
        bad_zero = [0.0] * 256
        bad_zero[0] = 1.0
        with self.assertRaises(ValueError):
            validate_probs_and_nll(bad_zero, 65)


if __name__ == "__main__":
    unittest.main()
