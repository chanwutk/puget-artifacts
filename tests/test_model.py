"""Check the shared cube scorer without downloading a checkpoint."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from puget.model import PugetPruner, TemporalPrunerBatch
from puget.model._branches import PugetBranches


class _Source(nn.Module):
    adapter = SimpleNamespace(assume_no_patch_padding=False)

    def __init__(self, temporal):
        super().__init__()
        self.temporal_head = nn.Identity() if temporal else None

    def spatial_only_logits(self, batch):
        return self._spatial_features_with_summaries(batch)[0].original_patches

    def _spatial_features_with_summaries(self, batch):
        features = torch.tensor([[[1., 0.], [3., 2.]]])
        return SimpleNamespace(original_patches=features, refined_patches=features), (), None

    def spatial_head(self, original, refined):
        return original

    def _temporal_from_summaries(self, timing, summaries, text):
        return torch.tensor([[0., 2.]])


class ModelTest(unittest.TestCase):
    def test_shared_spatial_scores_and_optional_temporal_product(self):
        batch = TemporalPrunerBatch(
            vision_inputs=torch.empty(1, 2, 2, 768),
            text_inputs=torch.empty(1, 1),
            patch_mask=torch.ones(1, 2, 2, dtype=torch.bool),
            frame_timestamps=torch.tensor([[0., 1.]]),
        ).to("cpu")
        self.assertTrue(batch.all_patches_valid)
        spatial = PugetPruner(_Source(temporal=False))(batch)
        combined = PugetPruner(_Source(temporal=True))(batch)
        torch.testing.assert_close(spatial.joint_logits, torch.tensor([[[2., 1.]]]))
        torch.testing.assert_close(
            combined.joint_logits[0, 0, 0].sigmoid(),
            torch.tensor(2.).sigmoid() * torch.tensor(1.).sigmoid(),
        )
        self.assertTrue(torch.equal(spatial.patch_mask, combined.patch_mask))

    def test_only_spatial_scoring_accepts_padded_patches(self):
        batch = TemporalPrunerBatch(
            vision_inputs=torch.empty(1, 2, 2, 768),
            text_inputs=torch.empty(1, 1),
            patch_mask=torch.tensor([[[True, True], [True, False]]]),
            frame_timestamps=torch.tensor([[0., 1.]]),
        ).to("cpu")
        self.assertFalse(batch.all_patches_valid)
        spatial = PugetPruner(_Source(temporal=False))(batch)
        torch.testing.assert_close(spatial.joint_logits, torch.tensor([[[2., 0.]]]))
        with self.assertRaisesRegex(ValueError, "unpadded"):
            PugetPruner(_Source(temporal=True)).frame_logits(batch)

    def test_spatial_chunks_reuse_the_prompt(self):
        sizes = []
        prompts = []

        def encode_vision(batch):
            sizes.append(batch.patch_mask.shape[1])
            return SimpleNamespace(refined_patches=batch.vision_inputs,
                                   original_patches=batch.vision_inputs)

        adapter = SimpleNamespace(
            encode_text=lambda batch: prompts.append(batch.text_inputs),
            spatial_query_embeddings=lambda count: None,
            prompt_forward=lambda text, query: (),
            encode_vision=encode_vision,
        )
        source = SimpleNamespace(adapter=adapter, spatial_head=lambda original, refined: original)
        frames = 514
        batch = TemporalPrunerBatch(
            vision_inputs=torch.arange(frames).reshape(1, frames, 1),
            text_inputs=torch.empty(1, 1),
            patch_mask=torch.ones(1, frames, 1, dtype=torch.bool),
            frame_timestamps=torch.arange(frames).reshape(1, frames),
            spatial_shapes=torch.ones(1, frames, 2, dtype=torch.long),
        )
        scores = PugetBranches.spatial_only_logits(source, batch)
        self.assertEqual(sizes, [512, 2])
        self.assertEqual(len(prompts), 1)
        self.assertTrue(torch.equal(scores, batch.vision_inputs))
