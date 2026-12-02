"""Verify paired TDT predictions, score the held-out test and copy illustrative clips."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import soundfile as sf


CONDITIONS = {"original": "Clean", "fan_20db": "20 dB", "fan_10db": "10 dB", "fan_5db": "5 dB"}
DOMAINS = {"crowd": 9994, "farfield": 1916, "sova": 1477}
METRICS = ("reference_words", "substitutions", "deletions", "insertions", "hypothesis_words")
MODELS = ("general", "expert")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, details):
    if not ok:
        raise ValueError(details)


def tally(records):
    c = Counter()
    for record in records:
        c.update({k: record[k] for k in METRICS})
        c["records"] += 1
        c["exact_matches"] += record["normalized_reference"] == record["normalized_prediction"]
        c["empty_references"] += not record["normalized_reference"]
    return c


def score(c):
    errors = sum(c[k] for k in ("substitutions", "deletions", "insertions"))
    return {**c, "word_errors": errors, "wer_percent": 100 * errors / c["reference_words"],
            "accuracy_percent": 100 * c["exact_matches"] / c["records"]}


def collect(root, selected):
    handin = root / "submission_112"
    prior = read(root / "reports/paired_test_results.json")
    general = Path(prior["checkpoints"]["mixed"]["path"])
    result = read(root / "runs/noise_extension_20261128T154946Z/extension_result.json")
    require(result["selected_overall_epoch"] == 42, "Unexpected selected checkpoint")
    ckpts = {"general": general, "expert": Path(result["selected_checkpoint"])}
    hashes = {k: digest(p) for k, p in ckpts.items()}
    require(hashes["general"] == prior["checkpoints"]["mixed"]["sha256"], "General checkpoint mismatch")
    evaluator_hash = digest(root / "evaluate.py")
    sets = {"general": general.parent.parent / "evaluation/best", "expert": handin / "evaluation"}
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(), "decoder": "TDT",
              "epochs": {"general": 35, "expert": 42}, "checkpoint_sha256": hashes,
              "normalization": "lowercase, collapse whitespace; punctuation retained",
              "accuracy_definition": "fraction of exact normalized utterance matches, including empty references",
              "evaluation_code_sha256": evaluator_hash, "conditions": {}, "predictions_verified": 0}
    example_rows = []
    for ex in selected:
        example_rows.append({**ex})
    for condition, label in CONDITIONS.items():
        pool = {m: Counter() for m in MODELS}
        domains = {}
        for domain, expected in DOMAINS.items():
            name = f"test_{domain}_{condition}"
            manifest = root / "data" / (name + ".jsonl")
            originals = root / "data" / f"test_{domain}_original.jsonl"
            mh = digest(manifest)
            arrays = {}
            domains[domain] = {"manifest_sha256": mh}
            for model in MODELS:
                pred = sets[model] / (name + ".jsonl")
                req = read(pred.with_suffix(".request.json"))
                sm = read(pred.with_suffix(".summary.json"))
                require(req["manifest_sha256"] == mh and req["checkpoint_sha256"] == hashes[model] and
                        req["evaluation_code_sha256"] == evaluator_hash, f"Input hashes differ for {pred}")
                require(sm["checkpoint"] == str(ckpts[model]) and sm["manifest"] == str(manifest) and
                        sm["predictions"] == str(pred) and sm["device"] == "cuda" and sm["batch_size"] == 16 and
                        sm["chunk_size"] == 64 and sm["decoder_branch"].startswith("transducer"), f"Unexpected setup: {pred}")
                arrays[model] = list(rows(pred))
                c = tally(arrays[model])
                stats = score(c)
                require(stats["records"] == expected and all(sm[k] == stats[k] for k in (*METRICS, "records", "word_errors")),
                        f"Saved summary disagrees with predictions: {pred}")
                require(sm["normalization"] == "lowercase and collapse whitespace; punctuation preserved", "Unexpected scoring")
                if model == "general":
                    old = prior["conditions"][label]["domains"][domain]["mixed"]
                    require(all(old[k] == stats[k] for k in (*METRICS, "records", "word_errors")), "General scores changed")
                domains[domain][model] = stats
                pool[model].update(c)
                report["predictions_verified"] += expected
            ids = set()
            for src, row, a, b in zip(rows(originals), rows(manifest), arrays["general"], arrays["expert"], strict=True):
                sid = src["id"]
                require(sid not in ids and row.get("source_id", row["id"]) == sid and
                        row["id"] == a["id"] == b["id"] and row["text"] == src["text"] == a["reference"] == b["reference"] and
                        row["audio_filepath"] == a["audio_filepath"] == b["audio_filepath"], f"Misaligned {name}/{sid}")
                ids.add(sid)
                if condition not in ("original", "fan_5db"):
                    continue
                for example in example_rows:
                    if example["domain"] != domain or example["source_id"] != sid:
                        continue
                    example["reference"] = row["text"]
                    example["duration_seconds"] = row["duration"]
                    original = condition == "original"
                    key = "original" if original else "noisy"
                    path = Path(row["audio_filepath"])
                    require(path.suffix.lower() == ".wav", f"Unexpected audio: {path}")
                    file_id = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:16]
                    rel = f"examples/{domain}_{file_id}_{condition}.wav"
                    target = handin / rel
                    target.parent.mkdir(exist_ok=True)
                    if sf.info(path).subtype == "PCM_16":
                        shutil.copyfile(path, target)
                    else:
                        audio, rate = sf.read(path)
                        sf.write(target, audio, rate, subtype="PCM_16")
                    example[key] = {"file": rel, "sha256": digest(target), "source_sha256": digest(path),
                                    "general": a["prediction"], "expert": b["prediction"]}
                    if not original:
                        example[key].update(snr_db=5, noise_clip=Path(row["noise_filepath"]).name,
                                            noise_offset_samples=row["mix"]["noise_offset_samples"])
        report["conditions"][label] = {"domains": domains, "pooled": {m: score(pool[m]) for m in MODELS}}
    require(all("original" in ex and "noisy" in ex for ex in example_rows), "Unmatched example selection")
    write(handin / "results/paired_35_42.json", report)
    write(handin / "results/examples.json", {"selection": "Illustrative cases selected after scoring. Population metrics include all test recordings.",
          "audio": "16-bit PCM WAV listening copies, original sample rate. Evaluation used source audio before PCM conversion.",
          "examples": example_rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--selection", type=Path, default=Path(__file__).with_name("example_selection.json"))
    args = parser.parse_args()
    collect(args.project.resolve(), read(args.selection))
