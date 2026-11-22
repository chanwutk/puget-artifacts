"""Exercise the native-dtype comparison used by checkpoint transfer."""

import unittest
from unittest.mock import patch

import torch

from transfers.tests.equivalence import assert_bit_equal
from transfers.load import load_pruner


class BitwiseEquivalenceTest(unittest.TestCase):
    def test_native_dtype_and_signed_zero(self):
        zero = torch.tensor([0.0], dtype=torch.bfloat16)
        assert_bit_equal(zero, zero.clone(), label="same")
        with self.assertRaises(AssertionError):
            assert_bit_equal(zero, -zero, label="sign bit")
        with self.assertRaises(AssertionError):
            assert_bit_equal(zero, zero.float(), label="dtype")



class DevelopmentLoaderTest(unittest.TestCase):
    def test_development_loader_defaults_to_original_revision(self):
        with patch("transfers.load.checkpoint_directory", return_value="snapshot") as directory, \
             patch("transfers.load.load_temporal_source"), \
             patch("transfers.load.FlashAttentionPruner"), \
             patch("transfers.load.load_tokenizer"):
            load_pruner("temporal-pft")
        directory.assert_called_once_with("temporal-pft", revision=None, local_dir=None)
