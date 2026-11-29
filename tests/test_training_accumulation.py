"""Accumulation regressions exercised against the installed course runtime."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightning"), "requires course runtime")
class TrainingAccumulationTests(unittest.TestCase):
    def test_benchmark_times_complete_optimizer_windows(self):
        from train import BenchmarkChecks
        import torch

        callback = BenchmarkChecks(warmup=1)
        trainer = SimpleNamespace(global_step=0, accumulate_grad_batches=2)
        module = SimpleNamespace(encoder=torch.nn.Linear(1, 1), device=torch.device("cpu"))
        with patch("train.time.perf_counter", side_effect=range(7)):
            callback.on_train_start(trainer, module)
            for index, step in enumerate([0, 1, 1, 2, 2, 3]):
                trainer.global_step = step
                callback.on_train_batch_end(trainer, module, {"loss": torch.tensor(1.5)}, None, index)
        self.assertEqual(callback.timings, [2, 2])
        self.assertEqual(callback.batch_timings, [1, 1, 1, 1])
        self.assertEqual(callback.seen_batches, 6)
        self.assertEqual(callback.losses, [3.0] * 6)

    def test_lightning_reaches_optimizer_cap_and_logs_unscaled_loss(self):
        from train import BenchmarkChecks, TrainingProgress
        import lightning.pytorch as pl
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        class TinyModel(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(1, 1, bias=False)
                torch.nn.init.constant_(self.encoder.weight, 1.0)
                self.raw_losses = []

            def training_step(self, batch, batch_idx):
                loss = self.encoder(batch[0]).square().mean()
                self.raw_losses.append(float(loss.detach()))
                self.log("train_loss", loss, on_step=True, on_epoch=False)
                return loss

            def train_dataloader(self):
                return DataLoader(TensorDataset(torch.ones(12, 1)), batch_size=1)

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory(prefix="proj1_accumulation_") as directory:
            check = BenchmarkChecks(warmup=1)
            progress = TrainingProgress(directory, "accumulated", interval=1, stdout_interval=100)
            trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1, max_steps=3,
                                 accumulate_grad_batches=2, limit_train_batches=6,
                                 callbacks=[check, progress], logger=False,
                                 enable_checkpointing=False, enable_progress_bar=False,
                                 enable_model_summary=False, default_root_dir=directory)
            model = TinyModel()
            trainer.fit(model)
            self.assertEqual(trainer.global_step, 3)
            self.assertEqual(check.seen_batches, 6)
            self.assertEqual(len(check.timings), 2)
            self.assertEqual(len(check.batch_timings), 4)
            self.assertTrue(check.gradients_checked and check.parameters_changed)
            rows = [json.loads(line) for line in (Path(directory) / "progress/accumulated/progress.jsonl").read_text().splitlines()]
            self.assertEqual([row["global_step"] for row in rows], [1, 2, 3])
            self.assertEqual([row["batch_in_epoch"] for row in rows], [2, 4, 6])
            for row, raw in zip(rows, model.raw_losses[1::2]):
                self.assertAlmostEqual(row["train_loss"], raw)
            for measured, raw in zip(check.losses, model.raw_losses):
                self.assertAlmostEqual(measured, raw)

    def test_stress_manifest_respects_cap_and_accumulated_batch_size(self):
        from train import stress_manifest
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            source = root / "data/train.jsonl"
            rows = [{"id": "too-long", "duration": 20.0, "text": "x" * 1000},
                    {"id": "long-a", "duration": 10.0, "text": "a"},
                    {"id": "long-b", "duration": 9.9, "text": "b"},
                    {"id": "dense-a", "duration": 8.0, "text": "c" * 100},
                    {"id": "dense-b", "duration": 7.0, "text": "d" * 90}]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            config = SimpleNamespace(manifest_filepath=source, batch_size=2, min_duration=0.3, max_duration=10)
            output = stress_manifest(root, config, accumulation=2, phase="mixed")
            result = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([row["id"] for row in result],
                             ["long-a", "long-b", "long-a", "long-b", "dense-a", "dense-b", "dense-a", "dense-b"])


if __name__ == "__main__":
    unittest.main()
