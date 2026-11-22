import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from reproduce.export import best_video_checkpoint, VIDEO_METRICS
from reproduce.media import download_media
from reproduce.preference_plan import bind_padding_labels, no_reuse
from reproduce.run import digest
from reproduce.replay import accepted_ranges, route_rows, rows


class ReproductionTest(unittest.TestCase):
    def write_snapshot(self, root, records):
        parquet = root / "train.parquet"
        pq.write_table(pa.Table.from_pylist(records), parquet)
        digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
        (root / "manifest.json").write_text(json.dumps({"files": {"train.parquet": digest}}))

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

    def test_media_selection_keeps_exact_indexes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive, index = root / "source.tar.gz", root / "archive-index"
            archive.touch()
            index.touch()
            locator = {"kind": "tar_member", "archive_path": "/old/archive",
                       "archive_index_path": "/old/index"}
            row = {"row": {"media_locator_json": json.dumps(locator)}}
            inputs = {"/old/archive": str(archive), "/old/index": str(index)}
            self.assertEqual(download_media({"examples": [row, row]}, inputs, root), inputs)

    def test_preference_phase_binds_same_teacher_in_both_splits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            teacher = {"path": "/teacher", "contract_sha256": "pinned"}
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps({"source_export": teacher}))
            inputs = {}
            for split in ("train", "validation"):
                path = root / f"{split}.json"
                path.write_text(json.dumps({
                    "split": split, "schema_version": "m611-selected-frame-labels-v2",
                    "inventory": {"path": str(inventory), "sha256": digest(inventory)},
                    "sample_count": 2,
                }))
                inputs[split] = (path, digest(path))
            path, checksum = bind_padding_labels(inputs, root)
            plan = json.loads(path.read_text())
            self.assertEqual(plan["source_export"], teacher)
            self.assertEqual(plan["validation_sample_count"], 2)
            self.assertEqual(bind_padding_labels(inputs, root), (path, checksum))

    def test_export_selects_by_stage_metric_and_breaks_ties_by_epoch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            for stage, (schema, metric, objective) in VIDEO_METRICS.items():
                with self.subTest(stage=stage):
                    plan.write_text(json.dumps({
                        "objective": objective, "output_dir": str(root / "run"),
                        "validation_data": {"sha256": "inventory"}, "validation_sample_count": 4,
                    }))
                    for epoch, loss in ((1, 0.5), (2, 0.3), (3, 0.3)):
                        result = {
                            "schema_version": schema,
                            "metadata": {
                                "epoch": str(epoch), "step": str(epoch * 100),
                                "checkpoint": str(root / "run" / f"checkpoint-{epoch * 100}"),
                                "checkpoint_model_sha256": f"checkpoint-{epoch}",
                                "run_plan_sha256": digest(plan),
                                "validation_inventory_sha256": "inventory",
                            },
                            "views": {"all": {
                                "sample_count": 4, "temporal_loss": 1 / epoch,
                                "loss": 1 / epoch, metric: loss,
                            }},
                        }
                        (root / f"epoch_{epoch:03}.json").write_text(json.dumps(result))
                    self.assertEqual(best_video_checkpoint(stage, plan, root),
                                     (root.resolve() / "run/checkpoint-200", "checkpoint-2"))
                    result["views"]["all"]["sample_count"] = 3
                    (root / "epoch_003.json").write_text(json.dumps(result))
                    with self.assertRaisesRegex(ValueError, "incomplete validation"):
                        best_video_checkpoint(stage, plan, root)

    def test_scratch_preference_join_preserves_every_target(self):
        with duckdb.connect() as connection:
            self.assertEqual(no_reuse(connection, []), [])
            result = connection.execute(
                "SELECT * FROM (VALUES ('one'), ('two')) AS targets(example_id) "
                "WHERE example_id NOT IN (SELECT example_id FROM reused)"
            ).fetchall()
            self.assertEqual(result, [("one",), ("two",)])


if __name__ == "__main__":
    unittest.main()
