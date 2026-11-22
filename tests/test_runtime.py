"""Check scoped attention and training-only recomputation."""

import copy
from contextlib import nullcontext
import unittest
from unittest.mock import patch

import torch
from torch import nn

from puget.model.common._attention import attention_context
from puget.runtime import flash_attention
from puget.training._checkpointing import _checkpoint_bound_method, _checkpoint_module


class RuntimeTest(unittest.TestCase):
    def test_flash_policy_applies_to_unmasked_calls_and_restores_scope(self):
        with patch.dict("os.environ", {"PUGET_ENFORCE_FA": "1"}), patch(
            "puget.runtime.sdpa_kernel", return_value=nullcontext()
        ) as kernel:
            with attention_context():
                kernel.assert_not_called()
            with flash_attention():
                with attention_context(torch.ones(1, dtype=torch.bool)):
                    kernel.assert_not_called()
                with attention_context():
                    kernel.assert_called_once()
            with attention_context():
                kernel.assert_called_once()

    def test_checkpointing_preserves_values_gradients_and_parameter_keys(self):
        original = nn.Sequential(nn.Linear(3, 4), nn.Dropout(), nn.GELU(), nn.Linear(4, 1))
        for enable in (_checkpoint_module, lambda model: _checkpoint_bound_method(model, "forward")):
            with self.subTest(enable=enable):
                baseline = copy.deepcopy(original)
                wrapped = copy.deepcopy(original)
                enable(wrapped)
                self.assertEqual(list(baseline.state_dict()), list(wrapped.state_dict()))
                x = torch.randn(2, 3)
                torch.manual_seed(42)
                expected = baseline(x)
                expected.sum().backward()
                torch.manual_seed(42)
                actual = wrapped(x)
                actual.sum().backward()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for left, right in zip(baseline.parameters(), wrapped.parameters(), strict=True):
                    torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
