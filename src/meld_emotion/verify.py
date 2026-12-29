"""Check that a bundle, run one line at a time, repeats the logits saved during training.

Reads the validation split only. The report holds totals, with no MELD text or labels.
"""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .data import LABEL_TO_ID, RAW_DIR, build_examples, read_split
from .metrics import scores
from .predict import EmotionPredictor, Line

TOLERANCE = 1e-3


def compare(predictor, examples, saved_logits, saved_labels):
    labels = np.array([LABEL_TO_ID[item.utterance.emotion] for item in examples])
    if not np.array_equal(labels, saved_labels):
        raise ValueError("The saved logits belong to different lines")
    fresh = np.stack([
        predictor.logits(Line(item.utterance.text, item.utterance.speaker),
                         [Line(line.text, line.speaker) for line in item.context])
        for item in examples
    ])
    same = fresh.argmax(axis=1) == saved_logits.argmax(axis=1)
    difference = float(np.abs(fresh - saved_logits).max())
    return {
        "lines": len(labels), "same_prediction": int(same.sum()), "largest_logit_difference": difference,
        "tolerance": TOLERANCE, "passed": bool(same.all() and difference <= TOLERANCE),
        "saved": scores(labels, saved_logits.argmax(axis=1)), "bundle": scores(labels, fresh.argmax(axis=1)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="The run the bundle was exported from")
    parser.add_argument("--data", type=Path, default=RAW_DIR, help="Folder holding the MELD transcripts")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    predictor = EmotionPredictor(args.bundle, args.device)
    examples = build_examples(read_split("validation", args.data), predictor.config["context_size"])
    with np.load(args.run / "validation_logits.npz", allow_pickle=False) as saved:
        result = compare(predictor, examples, saved["logits"], saved["labels"])
    result = {"split": "validation", "name": predictor.config.get("name"),
              "seed": predictor.config.get("seed"), "temperature": predictor.temperature,
              "abstain": predictor.abstain, **result, "device": str(predictor.device),
              "machine": f"{platform.system()} {platform.machine()}",
              "versions": {name: version(name) for name in ("torch", "transformers")}}
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
