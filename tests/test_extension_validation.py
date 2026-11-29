import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


@unittest.skipUnless(importlib.util.find_spec("lightning"), "requires course runtime")
class SplitDevelopmentWERTests(unittest.TestCase):
    def setUp(self):
        from extension_validation import SplitDevelopmentWER
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        clean = [{"id": name, "text": text, "audio_filepath": name + ".wav"}
                 for name, text in (("a", "one"), ("b", "two more"))]
        noise = [dict(r, id=r["id"] + "_fan_10db", source_id=r["id"], audio_filepath="fan_" + r["audio_filepath"],
                      mix={"requested_snr_db": 10.0}) for r in clean]
        samples = clean + noise
        manifest = self.root / "val.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in samples))

        class Dataset(list):
            def get_manifest_sample(self, i):
                return SimpleNamespace(audio_file=self[i]["audio_filepath"])

        self.callback = SplitDevelopmentWER(self.root, manifest, epoch_offset=40)
        self.loader = SimpleNamespace(dataset=Dataset(samples), sampler=range(4), batch_size=2)
        self.trainer = SimpleNamespace(val_dataloaders=self.loader, sanity_checking=False,
                                       world_size=1, current_epoch=0, global_step=16)
        self.module = Mock()

    def test_weighted_wer_and_replayed_epoch(self):
        import torch
        for clean_errors in (1, 0):
            self.callback.on_validation_epoch_start(self.trainer, self.module)
            for batch_idx, errors in enumerate((clean_errors, 2)):
                outputs = dict(val_wer_num=torch.tensor(errors), val_wer_denom=torch.tensor(3))
                self.callback.on_validation_batch_end(self.trainer, self.module, outputs, (None, [4, 8]), batch_idx)
            self.callback.on_validation_epoch_end(self.trainer, self.module)
        lines = self.callback.path.read_text().splitlines()
        self.assertEqual(len(lines), 1)
        result = json.loads(lines[0])
        self.assertEqual(result["overall_epoch"], 41)
        self.assertEqual(result["clean"]["wer_pct"], 0.0)
        self.assertAlmostEqual(result["fan_10db"]["wer_pct"], 200 / 3)
        self.assertAlmostEqual(result["pooled"]["wer_pct"], 100 / 3)
        self.assertEqual(self.callback.latest, result)

    def test_rejects_shuffled_sampling_and_crossing_boundary(self):
        self.loader.sampler = [2, 3, 0, 1]
        with self.assertRaisesRegex(ValueError, "manifest order"):
            self.callback.on_validation_epoch_start(self.trainer, self.module)
        self.loader.sampler = range(4)
        self.loader.batch_size = 3
        with self.assertRaisesRegex(ValueError, "condition boundary"):
            self.callback.on_validation_epoch_start(self.trainer, self.module)


if __name__ == "__main__":
    unittest.main()
