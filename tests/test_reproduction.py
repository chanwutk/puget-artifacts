import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import torch
from safetensors.torch import load_file, save_file

from reproduce.batches import project_ranges, video_inputs
from reproduce.export import best_checkpoint, export_checkpoint
from reproduce.media import complete_roster, fitted_grid
from reproduce.preferences import first_stable, temporal_masks
from reproduce.run import digest
from reproduce.roster import spatial_questions, split_questions, temporal_questions
from puget.training.validate import patch_ap
from reproduce import temporal_data
from reproduce.temporal_data import classify, select
from puget.data.spatial.config import BuildConfig
from puget.data.spatial.publish import _validate_view_rosters
from puget.data.spatial.records import CanonicalImage, NegativeKind, PromptFamily, PromptRecord, Split
from puget.data.spatial.views import expand_views
from puget.data.temporal_labels.common import VideoInfo
from puget.training.train import training_config
from puget.data.temporal_labels.prompting import load_prompts
from puget.verification.qwen import pack_video
from reproduce.replay import accepted_ranges, route_rows, rows


class ReproductionTest(unittest.TestCase):
    def write_snapshot(self, root, records):
        parquet = root / "train.parquet"
        pq.write_table(pa.Table.from_pylist(records), parquet)
        digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
        (root / "manifest.json").write_text(json.dumps({"files": {"train.parquet": digest}}))

    def test_spatial_corpus_keeps_both_views_with_a_custom_cap(self):
        image = CanonicalImage(
            "image", Path("image.png"), 320, 256, Split.TRAIN, (), (), {}, "broad", "coco",
        )
        prompt = PromptRecord(
            "prompt", image.physical_id, image.split, "Where is the dog?",
            PromptFamily.LOCATE, "template-set", "template", ("dog",),
            False, NegativeKind.RANDOM, image.source_aggregate, image.provenance_stratum,
        )
        for config in (BuildConfig(), BuildConfig(naflex_patch_cap=200)):
            tiles, naflex = expand_views((image,), (prompt,), config, workers=1)
            self.assertEqual({row.view_kind for row in naflex}, {"naflex_downscale", "naflex_no_downscale"})
            _validate_view_rosters({image.physical_id: image}, (prompt,), tiles, naflex, config)
            native = next(row for row in naflex if row.view_kind == "naflex_no_downscale")
            self.assertEqual(native.selected_patch_cap, config.naflex_patch_cap)
            self.assertLessEqual(native.grid_height * native.grid_width, config.naflex_patch_cap)

    def test_training_config_overrides_only_explicit_settings(self):
        defaults = [training_config(stage) for stage in (1, 2, 3)]
        self.assertEqual([config.epochs for config in defaults], [20, 5, 5])
        self.assertEqual([config.gradient_accumulation for config in defaults], [32, 6, 6])
        self.assertEqual(defaults[2].temporal_learning_rate, 1e-6)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.json"
            path.write_text('{"epochs": 2, "weight_decay": 0}')
            config = training_config(3, path)
            self.assertEqual((config.epochs, config.weight_decay), (2, 0))
            self.assertEqual(config.temporal_learning_rate, defaults[2].temporal_learning_rate)
            path.write_text('{"version": "other"}')
            with self.assertRaises(TypeError):
                training_config(3, path)

    def test_range_replay_and_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ranges = [{"start_seconds": 1.0, "end_seconds": 2.0}]
            self.write_snapshot(root, [
                {"sample_id": key, "training_label": label,
                 "question_only_answerable": question_only, "training_ranges": ranges}
                for key, label, question_only in [
                    ("keep", "accepted", False), ("drop", "accepted", True),
                    ("reject", None, False),
                ]
            ])
            self.assertEqual(accepted_ranges(root), {"keep": ranges})
            (root / "train.parquet").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Checksum differs"):
                list(rows(root))

    def test_reconstructed_roster_keeps_labels_and_groups_video_aliases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            labels, categories, qa = [root / name for name in ("labels", "categories", "llava")]
            for path in (labels, categories, qa):
                path.mkdir()
            subset = qa / "subset"
            subset.mkdir()
            (subset / "source_mc_qa.json").write_text(json.dumps([
                {"id": "same", "video": "liwei_youtube_videos/ytb_12345678901.mp4"},
                {"id": "other", "video": "NextQA/other.mp4"},
                {"id": "spare", "video": "NextQA/spare.mp4"},
            ]))
            self.write_snapshot(categories, [
                {"sample_id": "subset-same-00000-00", "category": "other_temporal"},
                {"sample_id": "subset-other-00001-00", "category": "no_temporal"},
                {"sample_id": "subset-spare-00002-00", "category": "no_temporal"},
            ])
            label = {
                "dataset": "videomarathon", "sample_id": "localized", "source_file": "qa.parquet",
                "source_record_id": "localized", "source_record_index": None,
                "video_id": "panda/12345678901.mp4", "video_source": "dataset",
                "video_archive": None, "training_label": "accepted", "question_only_answerable": False,
                "training_ranges": [{"start_seconds": 0.5, "end_seconds": 1.0}],
            }
            self.write_snapshot(labels, [label, {**label, "sample_id": "discard", "question_only_answerable": True}])
            temporal = list(temporal_questions(labels))
            self.assertEqual([row["sample_id"] for row in temporal], ["localized"])
            self.assertEqual(temporal[0]["ranges"], label["training_ranges"])
            spatial = spatial_questions(categories, qa, set(), 2)
            self.assertEqual(spatial[0]["sample_id"], "subset-same-00000-00")
            self.assertTrue(all(not row["localized"] for row in spatial))
            combined = temporal + spatial
            roster = split_questions(combined, 1)
            self.assertEqual(roster, split_questions(combined[::-1], 1))
            splits = {row["sample_id"]: row["split"] for row in roster}
            self.assertEqual(splits["localized"], splits["subset-same-00000-00"])
            self.assertEqual(set(splits.values()), {"train", "validation"})

    def test_selected_roster_stages_both_sources_for_training(self):
        class Reader:
            shape = (64, 96, 3)

            def __len__(self):
                return 5

            def __getitem__(self, index):
                return self

            def get_frame_timestamp(self, indices):
                return [(3 + index / 2, 3.5 + index / 2) for index in indices]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            qa = root / "subset"
            qa.mkdir()
            source_file = qa / "source_mc_qa.json"
            source_file.write_text(json.dumps([{
                "id": "llava", "video": "llava.mp4",
                "conversations": [
                    {"from": "human", "value": "<image> Where is it?\nA. Here\nB. There"},
                    {"from": "gpt", "value": "A."},
                ],
            }]))
            marathon = root / "marathon.parquet"
            pq.write_table(pa.Table.from_pylist([{
                "id": "marathon", "video": "marathon.mp4",
                "question": "When does it move? Options:\nA. Now\nB. Later", "answer": "B.",
            }]), marathon)
            ranges = [{"start_seconds": 0.1, "end_seconds": 0.4}]
            selected = [
                {"dataset": "llava_video_178k", "sample_id": "llava", "split": "train",
                 "source_record_id": "llava", "source_record_index": 0,
                 "source_file": "subset/source_mc_qa.json", "video_id": "llava.mp4", "localized": False},
                {"dataset": "videomarathon", "sample_id": "marathon", "split": "validation",
                 "source_record_id": "marathon", "video_id": "marathon.mp4", "localized": True, "ranges": ranges},
            ]
            for row in selected:
                (root / row["video_id"]).touch()
            decord = SimpleNamespace(VideoReader=lambda *args, **kwargs: Reader(), cpu=lambda _: None)
            with patch.dict(sys.modules, {"decord": decord}):
                roster = list(complete_roster(
                    selected, llava_qa=root, videomarathon_qa=marathon,
                    llava_videos=root, videomarathon_videos=root,
                ))
            self.assertEqual([row["split"] for row in roster], ["train", "validation"])
            self.assertEqual([row["answer"] for row in roster], ["A", "B"])
            self.assertEqual(roster[1]["ranges"], ranges)
            self.assertEqual(roster[1]["frame_indices"], [0, 1, 2, 4])
            self.assertEqual(roster[1]["timestamps"], [0., .5, 1., 2.])
            self.assertEqual(roster[1]["grid"], (2, 3))
            self.assertEqual(Path(roster[1]["video"]), root.resolve() / "marathon.mp4")
            frames = np.zeros((4, 64, 96, 3), dtype=np.uint8)
            tokenized = (torch.zeros((1, 64), dtype=torch.long), torch.ones((1, 64), dtype=torch.bool))
            with patch("reproduce.batches.tokenize_prompt", return_value=tokenized):
                batch = video_inputs(roster[1], None, {}, torch.device("cpu"), frames=frames)
            self.assertEqual(batch["target_frame_muse"].tolist(), [[True, True, False, False]])
            h, w = fitted_grid(1440, 2560, 512)
            self.assertLessEqual(256 * (h * w + ((h + 7) // 8) * ((w + 7) // 8)), 249_036)

    def test_distill_training_roster_keeps_only_fresh_acceptances_and_replay(self):
        replay = {"sample_id": "replay", "localized": False, "split": "validation"}
        included = {"sample_id": "accepted", "localized": True, "split": "train"}
        dropped = {"sample_id": "rejected", "localized": True, "split": "train",
                   "training_label": "accepted"}
        result = {**included, "outcome": "accepted", "ranges": [{"start_seconds": 0.5, "end_seconds": 1.0}]}
        with patch.object(temporal_data, "distill", side_effect=[result, {**dropped, "outcome": "rejected"}]) as distill:
            records = list(temporal_data.distill_rows([replay, included, dropped], None, None, accepted_only=True))
        self.assertEqual(records, [replay, result])
        self.assertEqual([call.args[0] for call in distill.call_args_list], [included, dropped])

    def test_route_replay_keeps_anchors_and_checks_question(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            anchor = {"text": "0:42", "mode_hint": "file_timeline"}
            question = "What happened at 0:42?"
            self.write_snapshot(root, [
                {"sample_id": "example", "status": "succeeded", "category": "timestamp",
                 "subtype": "test", "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                 "evidence": [], "timestamp_anchors": [anchor]}
            ])
            inputs = root / "inputs.jsonl"
            inputs.write_text(json.dumps({"sample_id": "example", "question": question}))
            self.assertEqual(list(route_rows(root, inputs))[0]["timestamp_anchors_json"], [anchor])
            inputs.write_text(json.dumps({"sample_id": "example", "question": "Different?"}))
            with self.assertRaisesRegex(ValueError, "Question digest differs"):
                list(route_rows(root, inputs))

    def test_checkpoint_export_uses_validation_and_checks_the_recorded_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "checkpoint-3"
            path.mkdir()
            model_file = path / "model.safetensors"
            save_file({"model.head.test": torch.ones(1)}, str(model_file))
            report = root / "validation.json"
            records = [
                {"checkpoint": path.name, "model_sha256": digest(model_file),
                 "macro_ap": ap, "loss": loss, "epoch": epoch, "step": epoch}
                for epoch, ap, loss in [(1, .5, .2), (2, .8, .3), (3, .8, .3)]
            ]
            records[2]["checkpoint"] = "checkpoint-4"
            report.write_text(json.dumps({"stage": 1, "checkpoints": records}))
            selected, checksum = best_checkpoint("spatial", report)
            self.assertEqual(selected, path.resolve())
            export_checkpoint("spatial", selected, root / "weights", checksum)
            self.assertEqual(list(load_file(root / "weights/model.safetensors")), ["head.test"])
            self.assertRaisesRegex(ValueError, "Checkpoint changed", export_checkpoint,
                                   "spatial", path, root / "bad", "0" * 64)

    def test_range_projection_and_preference_candidates(self):
        times = [0, 2, 2, 3, 25, 50]
        ranges = [{"start_seconds": 2.5, "end_seconds": 3.0}]
        self.assertEqual(project_ranges(times, ranges), [False, True, True, True, False, False])
        candidates = list(temporal_masks(times, ranges, 51))
        self.assertEqual(candidates[0][1].tolist(), [True, True, True])
        self.assertEqual(first_stable([True, False, True, True]), 2)
        self.assertIsNone(first_stable([False, False, True]))

    def test_temporal_candidates_keep_all_llava_and_the_longest_marathon(self):
        question = {"sample_id": "llava", "question": "What happens at 0:42?"}
        reply = SimpleNamespace(text=json.dumps({
            "category": "timestamp", "subtype": "provided_media_timestamp",
            "evidence": ["at 0:42"], "timestamp_anchors": [{"text": "0:42", "mode_hint": "file_timeline"}],
        }))
        route = classify(question, SimpleNamespace(respond=lambda **kwargs: reply))
        rows = [
            {**question, "dataset": "llava_video_178k"},
            {"sample_id": "short", "dataset": "videomarathon", "duration_seconds": 4},
            {"sample_id": "long", "dataset": "videomarathon", "duration_seconds": 18},
        ]
        selected = select(rows, {"llava": route, "short": route, "long": route}, per_kind=1)
        self.assertEqual([row["sample_id"] for row in selected], ["llava", "long"])

    def test_distillation_accepts_only_after_masked_video_votes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            intervals = [{"start_seconds": 1., "end_seconds": 2.}]
            proposal = json.dumps({"ranges": [{**intervals[0], "evidence": "the ball appears"}]})
            answers = iter(["B"] * 3 + ["A"] * 3 + [proposal] + ["A"] * 3)
            uploads, deletes = [], []
            client = SimpleNamespace(
                respond=lambda **kwargs: SimpleNamespace(text=next(answers)),
                upload=lambda path: (uploads.append(str(path)) or str(path), None),
                delete_file=deletes.append,
            )
            info = VideoInfo(10., 64, 64, "2/1")
            row = {"sample_id": "one", "video": "/unused.mp4", "question": "Where is the ball?",
                   "choices": {"A": "Here", "B": "There"}, "answer": "A"}
            route = {"category": "relative_segment", "subtype": "middle", "evidence": [], "timestamp_anchors": []}
            with (
                patch.object(temporal_data, "classify", return_value={**row, **route}) as classify_row,
                patch.object(temporal_data, "canonicalize_video", return_value=(root / "dense.mp4", "", info)),
                patch.object(temporal_data, "render_mask", return_value=("masked", info)),
            ):
                label = temporal_data.distill(row, load_prompts(temporal_data.PROMPTS), client, root)
            classify_row.assert_called_once_with(row, client)
            self.assertEqual(label["route"], route)
            self.assertEqual(label["training_ranges"], intervals)
            self.assertEqual(deletes, uploads[::-1])

    def test_qwen_keeps_the_full_coarse_stream_when_fine_is_empty_for_a_cube(self):
        base = np.array([1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3], dtype=np.int64)
        coarse = np.ones((2, 1, 1), dtype=bool)
        fine = np.zeros((2, 2, 2), dtype=bool)
        fine[0, 1, 1] = True
        ids, positions, stream = pack_video(
            base, 9, [coarse, fine], [torch.tensor([[10.], [20.]]), torch.tensor([[99.]])],
        )
        self.assertEqual(ids.tolist(), [1, 9, 9, 2, 9, 3])
        self.assertEqual(stream.flatten().tolist(), [10., 99., 20.])
        self.assertEqual(tuple(positions.shape), (3, 1, len(ids)))

    def test_patch_ap_is_tie_invariant(self):
        self.assertEqual(patch_ap(torch.tensor([1., 1.]), torch.tensor([True, False])), .5)
        self.assertIsNone(patch_ap(torch.ones(2), torch.zeros(2)))

    def test_optimizer_rejects_trainable_siglip_towers(self):
        from puget.training.optimizer import OptimizerPeaks, build_parameter_groups

        for path in ("vision_encoder", "text_encoder", "text_tail"):
            with self.subTest(path=path):
                model = torch.nn.Module()
                model.adapter = torch.nn.Module()
                owner = model if path == "text_tail" else model.adapter
                tower = torch.nn.Linear(1, 1)
                setattr(owner, path, tower)
                model.temporal_head = torch.nn.Linear(1, 1)
                peaks = OptimizerPeaks(1e-5, 2e-5)
                with self.assertRaisesRegex(ValueError, "SigLIP parameters must stay frozen"):
                    build_parameter_groups(model, peaks)
                tower.requires_grad_(False)
                groups = build_parameter_groups(model, peaks)
                self.assertEqual({group["lr_role"] for group in groups}, {"new_path"})

if __name__ == "__main__":
    unittest.main()
