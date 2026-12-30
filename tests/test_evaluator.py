"""Regression tests for leaderboard eligibility and independent story scoring."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hl_lm.interface import BaseHLLM
from scripts import eval as evaluator


def uniform_model():
    model = Mock(spec=BaseHLLM)
    model.predict.return_value = [1.0 / 256] * 256
    model.save.side_effect = lambda path: path.write_bytes(b"uniform")
    return model


class RecordTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.record = self.root / "record.json"
        self.splits = {}
        for name, stories in [("train", ["abc", "def"]), ("val", ["cab", "fed"])]:
            raw = evaluator.RECORD_SEP.join(stories).encode()
            (self.root / f"{name}.txt").write_bytes(raw)
            self.splits[name] = (len(stories), hashlib.sha256(raw).hexdigest())
        canonical = patch.object(evaluator, "CANONICAL_SPLITS", self.splits)
        canonical.start()
        self.addCleanup(canonical.stop)
        # Keep harness tests independent of the current leaderboard model.
        model = patch("hl_lm.model.HLLM", return_value=uniform_model())
        self.factory = model.start()
        self.addCleanup(model.stop)
        self.factory.load.side_effect = lambda _path: uniform_model()

    def test_debug_run_is_labelled_and_cannot_replace_a_record(self):
        result = evaluator.run_eval(self.root, max_val_stories=1, skip_samples=True)
        self.assertEqual(result["benchmark"], "hl-lm-v0.1-debug")
        self.record.write_text("keep me")
        for args in (
            {"max_train_stories": 1},
            {"max_val_stories": 1},
            {"max_val_stories": 2},
            {"model_cls_path": "hl_lm.model:Other"},
        ):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "record"):
                evaluator.run_eval(self.root, save_record=self.record, **args)
        self.assertEqual(self.record.read_text(), "keep me")

    def test_rewritten_manifest_cannot_authorize_changed_bytes(self):
        for name in self.splits:
            with self.subTest(name=name):
                path = self.root / f"{name}.txt"
                original = path.read_bytes()
                changed = b"x" + original[1:]
                path.write_bytes(changed)
                manifest = {f"{name}_sha256": hashlib.sha256(changed).hexdigest()}
                (self.root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, name):
                    evaluator.run_eval(self.root, save_record=self.record)
                self.factory.return_value.train.assert_not_called()
                self.assertFalse(self.record.exists())
                path.write_bytes(original)

    def test_story_count_is_checked_separately(self):
        self.splits["val"] = (3, self.splits["val"][1])
        with self.assertRaisesRegex(ValueError, "val"):
            evaluator.run_eval(self.root, save_record=self.record)

    def test_bad_reload_is_rejected_before_scoring(self):
        probe = uniform_model()
        probe.predict.return_value = [0.5 / 255] * 255 + [0.5]
        self.factory.load.side_effect = [probe]
        with self.assertRaisesRegex(RuntimeError, "Order-invariance"):
            evaluator.run_eval(self.root, save_record=self.record)
        self.assertFalse(self.record.exists())

    def test_full_run_scores_a_fresh_load_and_records_hashes(self):
        probe, scored = uniform_model(), uniform_model()
        self.factory.load.side_effect = [probe, scored]
        result = evaluator.run_eval(self.root, save_record=self.record, skip_samples=True)
        self.assertGreater(probe.predict.call_count, 0)
        self.assertEqual(scored.predict.call_count, result["val_bytes"])
        self.assertEqual(result["benchmark"], "hl-lm-v0.1")
        self.assertEqual(result, json.loads(self.record.read_text()))
        for name, (_, digest) in self.splits.items():
            self.assertEqual(result[f"{name}_sha256"], digest)


class ResetTests(unittest.TestCase):
    def test_equal_totals_can_hide_different_story_losses(self):
        class Alternating:
            flip = False

            def reset(self):
                self.flip = not self.flip

            def predict(self):
                p = 0.25 if self.flip else 0.125
                return [p, p] + [(1 - 2 * p) / 254] * 254

            def update(self, byte):
                pass

        # Both orders cost five bits in total, but each story changes by one bit.
        with self.assertRaisesRegex(RuntimeError, "Order-invariance"):
            evaluator.verify_order_invariance(Alternating(), [b"\0", b"\1"])

    def test_probe_samples_more_than_first_two_stories(self):
        model = uniform_model()
        evaluator.verify_order_invariance(model, [bytes([i]) for i in range(30)])
        seen = [call.args[0] for call in model.update.call_args_list]
        self.assertGreater(len(set(seen)), 2)
        self.assertTrue(all(seen.count(b) >= 2 for b in set(seen)))
