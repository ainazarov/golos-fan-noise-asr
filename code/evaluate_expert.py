"""Run the epoch-42 TDT decoder on the twelve fixed course test manifests.

Run on the course machine with --project /tf/ai_nazarov/proj1.
Keep the same batch size, chunking, code and audio as the epoch-35 evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    output = root / "submission_112/evaluation"
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads((root / "runs/noise_extension_20261128T154946Z/extension_result.json").read_text())
    if result["selected_overall_epoch"] != 42:
        raise ValueError("Expected the previously selected epoch 42")
    checkpoint = Path(result["selected_checkpoint"])
    model_hash = digest(checkpoint)
    eval_code = root / "evaluate.py"
    evaluator_hash = digest(eval_code)
    for domain in ("sova", "farfield", "crowd"):
        for condition in ("original", "fan_5db", "fan_10db", "fan_20db"):
            name = f"test_{domain}_{condition}"
            manifest = root / "data" / (name + ".jsonl")
            pred = output / (name + ".jsonl")
            summary = pred.with_suffix(".summary.json")
            receipt = pred.with_suffix(".request.json")
            inputs = dict(checkpoint=str(checkpoint), checkpoint_sha256=model_hash,
                          evaluation_code_sha256=evaluator_hash, manifest=str(manifest),
                          manifest_sha256=digest(manifest), batch_size=16)
            if receipt.exists() and json.loads(receipt.read_text()) != inputs:
                raise ValueError(f"Existing request for {name} has different inputs")
            if pred.exists() and summary.exists() and receipt.exists():
                continue
            if not receipt.exists() and (pred.exists() or summary.exists()):
                raise FileExistsError(f"Found an unidentified prediction or summary for {name}")
            receipt.write_text(json.dumps(inputs, indent=2))
            print(name, flush=True)
            subprocess.run([sys.executable, "-u", "-B", str(eval_code), "--checkpoint", str(checkpoint),
                            "--manifest", str(manifest), "--output", str(pred), "--batch-size", "16",
                            "--device", "cuda", "--overwrite"], cwd=root, check=True)
    print("Epoch-42 evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
