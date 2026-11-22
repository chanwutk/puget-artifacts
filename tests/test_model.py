"""Check the shared cube scorer without downloading a checkpoint."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from puget.model import PugetPruner


class _Source(nn.Module):
    adapter = SimpleNamespace(assume_no_patch_padding=False)

    def __init__(self, temporal):
        super().__init__()
        self.temporal_head = nn.Identity() if temporal else None

    def _spatial_features_with_summaries(self, batch):
        features = torch.tensor([[[1., 0.], [3., 2.]]])
        return SimpleNamespace(original_patches=features, refined_patches=features), (), None

    def spatial_head(self, original, refined):
        return original

    def _temporal_from_summaries(self, timing, summaries, text):
        return torch.tensor([[0., 2.]])


class ModelTest(unittest.TestCase):
    def test_shared_spatial_scores_and_optional_temporal_product(self):
        batch = SimpleNamespace(
            patch_mask=torch.tensor([[[True, True], [True, False]]]),
            frame_timestamps=torch.tensor([[0., 1.]]),
        )
        spatial = PugetPruner(_Source(temporal=False))(batch)
        combined = PugetPruner(_Source(temporal=True))(batch)
        torch.testing.assert_close(spatial.joint_logits, torch.tensor([[[2., 0.]]]))
        torch.testing.assert_close(
            combined.joint_logits[0, 0, 0].sigmoid(),
            torch.tensor(2.).sigmoid() * torch.tensor(1.).sigmoid(),
        )
        self.assertEqual(combined.joint_logits[0, 0, 1], 0.)
        self.assertTrue(torch.equal(spatial.patch_mask, combined.patch_mask))
