"""Exercise the native-dtype comparison used by checkpoint transfer."""

import unittest

import torch

from transfers.equivalence import assert_bit_equal


class BitwiseEquivalenceTest(unittest.TestCase):
    def test_native_dtype_and_signed_zero(self):
        zero = torch.tensor([0.0], dtype=torch.bfloat16)
        assert_bit_equal(zero, zero.clone(), label="same")
        with self.assertRaises(AssertionError):
            assert_bit_equal(zero, -zero, label="sign bit")
        with self.assertRaises(AssertionError):
            assert_bit_equal(zero, zero.float(), label="dtype")
