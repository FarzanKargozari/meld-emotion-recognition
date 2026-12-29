"""Predict the emotion of one line, using earlier lines from the conversation as context."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .bundle import MANIFEST, calibrate, read_manifest
from .data import LABELS, clean_text, render_line
from .metrics import softmax
from .modeling import configure_tokenizer, encode, pick_device


@dataclass(frozen=True)
class Line:
    text: str
    speaker: str = "Speaker"


class LineTooLongError(ValueError):
    """The target line alone does not fit; only context may be cut."""


class EmotionPredictor:
    """Load an exported bundle, or a training run that still holds its validation logits."""

    def __init__(self, run, device="cpu"):
        run = Path(run)
        if (run / MANIFEST).exists():
            self.config = read_manifest(run)
            self.temperature, self.abstain = self.config["temperature"], self.config["abstain"]
        else:
            self.config = json.loads((run / "config.json").read_text())
            self.temperature, self.abstain = calibrate(run)
        self.threshold = self.abstain["threshold"] if self.abstain else None
        self.device = pick_device(device)
        self.tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(run / "model"))
        self.model = AutoModelForSequenceClassification.from_pretrained(run / "model").to(self.device).eval()

    def render(self, line, context):
        """Mirror the training input: only the most recent configured lines are used."""
        limit = self.config["context_size"]
        recent = context[-limit:] if limit else []
        use_speakers = self.config["use_speakers"]
        history = " ".join(render_line(clean_text(item.speaker), clean_text(item.text), use_speakers)
                           for item in recent)
        return history, render_line(clean_text(line.speaker), clean_text(line.text), use_speakers)

    def encode(self, line, context=()):
        history, target = self.render(line, list(context))
        limit = self.config["max_length"]
        needed = len(self.tokenizer("", target)["input_ids"])
        if needed > limit:
            raise LineTooLongError(f"The line needs {needed} tokens; the model reads at most {limit}")
        return encode(self.tokenizer, history, target, limit)

    @torch.inference_mode()
    def logits(self, line, context=()):
        inputs = {key: torch.tensor([value], device=self.device)
                  for key, value in self.encode(line, context).items()}
        return self.model(**inputs).logits.float().cpu().numpy()[0]

    def predict(self, line, context=()):
        probabilities = softmax(self.logits(line, context)[None] / self.temperature)[0]
        ranked = np.argsort(-probabilities)
        return {
            "emotion": LABELS[int(ranked[0])], "confidence": float(probabilities[ranked[0]]),
            "uncertain": self.threshold is None or bool(probabilities[ranked[0]] < self.threshold),
            "probabilities": {LABELS[int(index)]: float(probabilities[index]) for index in ranked},
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="Exported bundle, or a run folder such as artifacts/NAME/seed_42")
    parser.add_argument("--text", required=True)
    parser.add_argument("--speaker", default="Speaker")
    parser.add_argument("--context", action="append", default=[], metavar="[SPEAKER:]TEXT",
                        help="An earlier line, oldest first; repeat as needed")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="cpu")
    args = parser.parse_args(argv)

    context = []
    for entry in args.context:
        speaker, separator, text = entry.partition(":")
        context.append(Line(text, speaker) if separator else Line(entry))
    predictor = EmotionPredictor(args.run, args.device)
    print(json.dumps(predictor.predict(Line(args.text, args.speaker), context), indent=2))


if __name__ == "__main__":
    main()
