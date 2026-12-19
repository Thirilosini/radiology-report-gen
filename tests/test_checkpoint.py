import unittest

import torch

from models.classifier_gradcam import unpack_checkpoint


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_training_script_checkpoint_format(self):
        weights = {"layer.weight": torch.zeros(2, 2)}
        state, labels = unpack_checkpoint(
            {"state_dict": weights, "classes": ["normal", "finding"], "val_acc": 0.9}
        )
        self.assertEqual(list(state), list(weights))
        self.assertTrue(torch.equal(state["layer.weight"], weights["layer.weight"]))
        self.assertEqual(labels, ["normal", "finding"])

    def test_legacy_model_state_dict_format(self):
        weights = {"layer.weight": torch.ones(2, 2)}
        state, labels = unpack_checkpoint(
            {"model_state_dict": weights, "classes": ["normal", "finding"]}
        )
        self.assertEqual(state, weights)
        self.assertEqual(labels, ["normal", "finding"])

    def test_raw_state_dict_format(self):
        weights = {"layer.weight": torch.ones(2, 2)}
        state, labels = unpack_checkpoint(weights)
        self.assertEqual(state, weights)
        self.assertIsNone(labels)

    def test_rejects_checkpoint_without_weights(self):
        with self.assertRaisesRegex(ValueError, "no 'model_state_dict' or 'state_dict'"):
            unpack_checkpoint({"classes": ["normal"], "val_acc": 0.9})


if __name__ == "__main__":
    unittest.main()
