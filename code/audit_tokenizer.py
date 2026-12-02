"""Measure a SentencePiece vocabulary on already normalized ASR manifests."""
import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm


def audit(processor, manifest):
    counts = dict(utterances=0, words=0, pieces=0, unknown_pieces=0, exact_roundtrips=0)
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            text = json.loads(line)["text"]
            ids = processor.encode(text, out_type=int)
            counts["utterances"] += 1
            counts["words"] += len(text.split())
            counts["pieces"] += len(ids)
            counts["unknown_pieces"] += ids.count(processor.unk_id())
            counts["exact_roundtrips"] += processor.decode(ids) == text
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.model))
    phrase = "привет мир"
    result = {
        "vocab_size": tokenizer.get_piece_size(),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "unknown_id": tokenizer.unk_id(),
        "example": {"text": phrase, "ids": tokenizer.encode(phrase), "pieces": tokenizer.encode(phrase, out_type=str)},
        "splits": {path.name: audit(tokenizer, path) for path in args.manifests},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
