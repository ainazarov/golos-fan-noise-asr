"""Transcribe one or more WAV files using a submitted standalone NeMo model."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    import torch
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(args.model.resolve()), map_location="cpu")
    model.to(args.device).eval()
    model.change_decoding_strategy(decoder_type="rnnt", verbose=False)
    with torch.inference_mode():
        hypotheses = model.transcribe(
            audio=[str(path.resolve()) for path in args.audio],
            batch_size=1, return_hypotheses=True, num_workers=0, verbose=False,
        )
    if isinstance(hypotheses, tuple):
        hypotheses = hypotheses[0]
    if len(hypotheses) != len(args.audio):
        raise RuntimeError("Transcription count differs from the number of input files")
    for path, hypothesis in zip(args.audio, hypotheses):
        print(json.dumps({"file": path.name, "text": hypothesis.text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
