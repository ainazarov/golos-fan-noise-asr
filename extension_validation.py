"""Record clean and fixed-10 dB development WER from the native NeMo validation pass."""
from datetime import datetime, timezone
import json
from pathlib import Path

from lightning.pytorch.callbacks import Callback


class SplitDevelopmentWER(Callback):
    """Split an ordered paired manifest where the condition boundary is a batch boundary."""

    def __init__(self, run_dir, manifest, epoch_offset=40):
        super().__init__()
        self.path = Path(run_dir) / "noise_metrics.jsonl"
        self.epoch_offset = epoch_offset
        self.latest = None
        with Path(manifest).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        self.size = len(rows) // 2
        if self.size == 0 or len(rows) != 2 * self.size:
            raise ValueError("Expected equal, nonempty original and fixed-noise development sets")
        clean, noisy = rows[:self.size], rows[self.size:]
        if len({row["id"] for row in clean}) != self.size:
            raise ValueError("Repeated original development recording")
        for original, mixed in zip(clean, noisy):
            if (original["id"] != mixed.get("source_id")
                    or original["text"] != mixed["text"]
                    or mixed.get("mix", {}).get("requested_snr_db") != 10):
                raise ValueError("Fixed 10 dB development manifest is not paired with its original")
        self.audio_paths = [row["audio_filepath"] for row in rows]
        self.words = sum(len(row["text"].split()) for row in clean)

    def on_validation_epoch_start(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        loader = trainer.val_dataloaders
        if isinstance(loader, (list, tuple)):
            loader, = loader
        if trainer.world_size != 1:
            raise ValueError("Condition-specific validation requires a single evaluation device")
        n = len(self.audio_paths)
        if len(loader.dataset) != n or list(loader.sampler) != list(range(n)):
            raise ValueError("Validation must use every recording in manifest order")
        if not loader.batch_size or self.size % loader.batch_size != 0:
            raise ValueError(f"Validation batch size must divide {self.size} to preserve the condition boundary")
        actual = [str(loader.dataset.get_manifest_sample(i).audio_file) for i in range(n)]
        if actual != self.audio_paths:
            raise ValueError("Loaded validation recordings differ from the ordered development manifest")
        self.seen = 0
        self.totals = {key: {"errors": 0, "words": 0, "records": 0} for key in ("clean", "fan_10db")}

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.sanity_checking:
            return
        records = len(batch[1])  # Per-utterance audio lengths from the NeMo validation batch.
        if self.seen < self.size < self.seen + records:
            raise ValueError("A validation batch crossed the clean/noisy condition boundary")
        counts = self.totals["clean" if self.seen < self.size else "fan_10db"]
        counts["errors"] += int(outputs["val_wer_num"].item())
        counts["words"] += int(outputs["val_wer_denom"].item())
        counts["records"] += records
        self.seen += records

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        for counts in self.totals.values():
            if counts["records"] != self.size or counts["words"] != self.words or self.words <= 0:
                raise ValueError(f"Validation coverage differs from the paired manifest: {counts}")
        self.totals["pooled"] = {
            key: self.totals["clean"][key] + self.totals["fan_10db"][key]
            for key in ("records", "errors", "words")
        }
        for condition, counts in self.totals.items():
            counts["wer_pct"] = 100 * counts["errors"] / counts["words"]
            if condition != "pooled":
                pl_module.log(f"val_wer_{condition}", counts["wer_pct"] / 100, on_step=False, on_epoch=True)
        epoch = int(trainer.current_epoch) + 1
        row = dict(epoch=epoch, overall_epoch=self.epoch_offset + epoch, global_step=int(trainer.global_step),
                   utc=datetime.now(timezone.utc).isoformat(), **self.totals)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        previous = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                previous = [entry for entry in map(json.loads, stream) if entry["epoch"] < epoch]
        tmp = self.path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(entry) + "\n" for entry in [*previous, row]), encoding="utf-8")
        tmp.replace(self.path)
        self.latest = row
