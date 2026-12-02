"""Paired utterance bootstrap of the general-minus-expert difference in corpus WER."""
import argparse
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np


def sample_domain(general, expert):
    rows = []
    with general.open(encoding="utf-8") as left, expert.open(encoding="utf-8") as right:
        for a, b in zip_longest(left, right):
            if a is None or b is None:
                raise ValueError(f"Different number of predictions for {general.name}")
            a, b = json.loads(a), json.loads(b)
            if any(a[k] != b[k] for k in ("id", "audio_filepath", "normalized_reference", "reference_words")):
                raise ValueError(f"Unpaired predictions in {general.name}")
            diff = sum(a[k] - b[k] for k in ("deletions", "insertions", "substitutions"))
            rows.append((diff, a["reference_words"]))
    return np.array(rows, dtype=np.int64)


def interval(domains, replicates=5000):
    rng = np.random.default_rng(112)
    scores = []
    for start in range(0, replicates, 32):
        n = min(32, replicates - start)
        totals = np.zeros((n, 2), dtype=np.int64)
        for data in domains:
            indices = rng.integers(len(data), size=(n, len(data)))
            totals += data[indices].sum(axis=1)
        scores.extend(100 * totals[:, 0] / totals[:, 1])
    errors, words = sum(group.sum(axis=0) for group in domains)
    low, high = np.percentile(scores, [2.5, 97.5])
    return dict(reduction_pp=100 * errors / words, low_pp=low, high_pp=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("general_predictions", type=Path)
    parser.add_argument("expert_predictions", type=Path)
    args = parser.parse_args()
    report = dict(replicates=5000, seed=112, unit="paired utterance within speech corpus",
                  statistic="WER general minus expert (percentage points)", conditions={})
    for name, label in (("original", "Clean"), ("fan_20db", "20 dB"), ("fan_10db", "10 dB"), ("fan_5db", "5 dB")):
        domains = []
        for domain in ("crowd", "farfield", "sova"):
            filename = f"test_{domain}_{name}.jsonl"
            domains.append(sample_domain(args.general_predictions / filename, args.expert_predictions / filename))
        report["conditions"][label] = interval(domains)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
