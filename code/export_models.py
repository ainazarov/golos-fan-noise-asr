"""Export and verify the two HW1 NeMo archives on the course machine, using CPU."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile

os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "1")
os.environ.setdefault("STRICT_NUMBA_COMPAT_CHECK", "0")

import torch
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel as ASR
from omegaconf import OmegaConf, open_dict


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return digest(stream)


def transcribe(model, audio):
    model.eval()
    model.change_decoding_strategy(decoder_type="rnnt", verbose=False)
    torch.manual_seed(112)
    with torch.inference_mode():
        out = model.transcribe(audio=[str(audio)], batch_size=1, num_workers=0,
                               return_hypotheses=True, verbose=False)
    return out[0].text


def export(root, out, name, source, phase, epoch, audio, token_hashes):
    final = out / "models" / (name + ".nemo")
    temporary = final.with_suffix(".partial.nemo")
    if final.exists():
        raise FileExistsError(final)
    print("Reading", source, flush=True)
    state = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    identity = state["proj1"]
    if (identity["phase"], identity["vocab_size"], identity["tokenizer_sha256"]) != (
        phase, 112, token_hashes["tokenizer.model"]
    ):
        raise ValueError("Unexpected checkpoint identity")
    checkpoint_hash = file_hash(source)
    if phase == "mixed":
        paired = json.loads((root / "reports/paired_test_results.json").read_text())
        if checkpoint_hash != paired["checkpoints"]["mixed"]["sha256"]:
            raise ValueError("Unexpected general checkpoint checksum")
    # NeMo also reads validation loader options when transcribing individual files.
    cfg = OmegaConf.create(OmegaConf.to_container(state["hyper_parameters"]["cfg"], resolve=True))
    with open_dict(cfg):
        for field in ("train_ds", "validation_ds", "test_ds"):
            if cfg.get(field) is not None:
                cfg[field].manifest_filepath = None
                cfg[field].pop("augmentor", None)
        cfg.tokenizer = {"dir": str(root / "tokenizer112"), "type": "bpe"}
    model = ASR(cfg=cfg)
    model.load_state_dict(state["state_dict"], strict=True)
    del state
    with open_dict(model.cfg.tokenizer):
        model.cfg.tokenizer.dir = "."
    expected = transcribe(model, audio["audio_filepath"])
    if not expected.strip():
        raise ValueError("Empty reference-checkpoint prediction on smoke audio")
    print("Writing", temporary, flush=True)
    model.save_to(str(temporary))
    del model
    gc.collect()

    with tarfile.open(temporary, "r:*") as archive:
        members = [m for m in archive.getmembers() if m.isfile()]
        for key, expected_hash in token_hashes.items():
            match, = (m for m in members if m.name.endswith(key))
            if digest(archive.extractfile(match)) != expected_hash:
                raise ValueError("Bundled tokenizer differs: " + key)
        config_member, = (m for m in members if m.name.endswith("model_config.yaml"))
        config_text = archive.extractfile(config_member).read().decode()
        if str(root) in config_text or "/share/" in config_text:
            raise ValueError("A course-machine path remains in the archived config")

    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as empty:
        os.chdir(empty)
        try:
            restored = ASR.restore_from(str(temporary), map_location=torch.device("cpu"))
            assert restored.tokenizer.vocab_size == 112
            prediction = transcribe(restored, audio["audio_filepath"])
        finally:
            os.chdir(previous)
    if prediction != expected:
        raise ValueError("Restored and source predictions differ")
    temporary.replace(final)
    return {
        "model": final.relative_to(out).as_posix(), "overall_epoch": epoch,
        "phase": phase, "source_checkpoint": source.relative_to(root).as_posix(),
        "source_sha256": checkpoint_hash, "bytes": final.stat().st_size, "sha256": file_hash(final),
        "embedded_tokenizer_sha256": token_hashes, "vocabulary_size": 112,
        "smoke_test": {"record_id": audio.get("id"), "reference": audio["text"],
                       "source_prediction": expected, "restored_prediction": prediction,
                       "device": "cpu", "decoder": "TDT", "working_directory": "empty temporary directory"},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=["general_e35", "expert_e42"], required=True)
    args = p.parse_args()
    root, out = args.project.resolve(), args.output.resolve()
    for folder in ("models", "results"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    paired = json.loads((root / "reports/paired_test_results.json").read_text())
    extension = root / "runs/noise_extension_20261128T154946Z/extension_result.json"
    selected = json.loads(extension.read_text())
    assert selected["selected_overall_epoch"] == 42
    model_source = {"expert_e42": (Path(selected["selected_checkpoint"]), "noise_extension", 42),
                    "general_e35": (Path(paired["checkpoints"]["mixed"]["path"]), "mixed", 35)}
    tokenizer = root / "tokenizer112"
    hashes = {name: file_hash(tokenizer / name) for name in ("tokenizer.model", "tokenizer.vocab", "vocab.txt")}
    with (root / "data/test_crowd_original.jsonl").open() as stream:
        audio = next(row for row in map(json.loads, stream)
                     if 1 <= row["duration"] <= 4 and 2 <= len(row["text"].split()) <= 6)
    record = export(root, out, args.model, *model_source[args.model], audio, hashes)
    report = out / "results" / (args.model + "_export.json")
    report.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Verified", record["model"], record["bytes"], record["sha256"], flush=True)


if __name__ == "__main__":
    main()
