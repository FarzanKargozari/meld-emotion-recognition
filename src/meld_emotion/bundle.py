"""Export a trained run as a self-contained inference bundle, and check a bundle before use.

A run folder keeps validation labels beside the weights, because calibration needs them. A bundle
stores only the fitted temperature and threshold, so it holds no MELD text or labels.
"""

import argparse
import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .data import LABELS
from .metrics import choose_threshold, fit_temperature, softmax

MANIFEST = "bundle.json"
FORMAT = 1
MODEL_FILES = {
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.json", "vocab.txt", "merges.txt",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def calibrate(run):
    """Fit the temperature and the abstain threshold on a run's saved validation logits."""
    with np.load(Path(run) / "validation_logits.npz", allow_pickle=False) as saved:
        logits, labels = saved["logits"], saved["labels"]
    temperature = fit_temperature(logits, labels)
    return temperature, choose_threshold(softmax(logits / temperature), labels)


def export_bundle(run, output):
    run, output = Path(run), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty")
    config = json.loads((run / "config.json").read_text())
    temperature, abstain = calibrate(run)
    (output / "model").mkdir(parents=True, exist_ok=True)
    for source in sorted((run / "model").iterdir()):
        if source.name in MODEL_FILES:
            shutil.copyfile(source, output / "model" / source.name)
    manifest = {
        "format": FORMAT, "name": config.get("name"), "seed": config.get("seed"),
        "base_model": config.get("model"), "base_revision": config.get("resolved_revision"),
        "labels": list(LABELS), "context_size": config["context_size"],
        "use_speakers": config["use_speakers"], "max_length": config["max_length"],
        "temperature": temperature, "abstain": abstain,
        "exported_with": {name: version(name) for name in ("torch", "transformers")},
        "sha256": {path.name: file_sha256(path) for path in sorted((output / "model").iterdir())},
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(folder):
    """Return a bundle's settings, or raise when a file was changed, added or lost."""
    folder = Path(folder)
    manifest = json.loads((folder / MANIFEST).read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"Unsupported bundle format: {manifest.get('format')}")
    if manifest["labels"] != list(LABELS):
        raise ValueError("The bundle's emotions differ from this code's emotions")
    found = {path.name: file_sha256(path) for path in (folder / "model").iterdir()}
    if found != manifest["sha256"]:
        changed = sorted(name for name in found.keys() | manifest["sha256"].keys()
                         if found.get(name) != manifest["sha256"].get(name))
        raise ValueError(f"Bundle files differ from the manifest: {', '.join(changed)}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="Folder such as artifacts/NAME/seed_123")
    parser.add_argument("--output", type=Path, required=True, help="New folder, such as bundles/NAME")
    args = parser.parse_args(argv)
    manifest = export_bundle(args.run, args.output)
    print(json.dumps({key: manifest[key] for key in ("name", "seed", "temperature", "abstain")}, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
