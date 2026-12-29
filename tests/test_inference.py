"""Bundles must repeat the training run exactly, hold no labels, and fail loudly when changed."""

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from meld_emotion import benchmark
from meld_emotion.bundle import MANIFEST, export_bundle, read_manifest
from meld_emotion.data import LABEL_TO_ID, build_examples, read_split
from meld_emotion.metrics import choose_threshold
from meld_emotion.modeling import DialogueDataset, collect_logits
from meld_emotion.predict import EmotionPredictor, Line, LineTooLongError
from meld_emotion.verify import compare


@pytest.fixture
def bundle(run, tmp_path):
    export_bundle(run, tmp_path / "bundle")
    return tmp_path / "bundle"


def test_bundle_predicts_the_same_as_its_run(run, bundle):
    line, context = Line("Hello", "Ross"), [Line("one"), Line("two")]
    assert EmotionPredictor(bundle).predict(line, context) == EmotionPredictor(run).predict(line, context)


def test_bundle_holds_only_model_files_and_settings(run, bundle):
    (run / "model" / "training_args.bin").write_bytes(b"private")
    export_bundle(run, bundle.parent / "second")
    names = {path.name for path in (bundle.parent / "second").rglob("*") if path.is_file()}
    assert "validation_logits.npz" not in names
    assert "training_args.bin" not in names
    assert {MANIFEST, "model.safetensors", "tokenizer.json"} <= names


def test_changed_weights_are_refused(bundle):
    path = bundle / "model" / "model.safetensors"
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="model.safetensors"):
        EmotionPredictor(bundle)


def test_unknown_format_and_other_labels_are_refused(bundle):
    manifest = json.loads((bundle / MANIFEST).read_text())
    for change in ({"format": 99}, {"labels": ["happy"]}):
        (bundle / MANIFEST).write_text(json.dumps({**manifest, **change}))
        with pytest.raises(ValueError):
            read_manifest(bundle)


def test_export_never_overwrites(run, bundle):
    with pytest.raises(FileExistsError):
        export_bundle(run, bundle)


def test_single_line_inference_matches_the_batched_training_path(transcript, run, bundle):
    predictor = EmotionPredictor(bundle)
    examples = build_examples(read_split("train", transcript, verify=False), 2)
    dataset = DialogueDataset(examples, predictor.tokenizer, True, 32)
    loader = DataLoader(dataset, batch_size=5, collate_fn=DataCollatorWithPadding(predictor.tokenizer))
    saved = collect_logits(predictor.model, loader, torch.device("cpu"))
    labels = np.array([LABEL_TO_ID[item.utterance.emotion] for item in examples])
    assert compare(predictor, examples, saved, labels)["passed"]
    assert not compare(predictor, examples, saved + 1, labels)["passed"]
    with pytest.raises(ValueError):
        compare(predictor, examples, saved, labels[::-1])


def test_a_target_beyond_the_limit_is_an_error_but_long_context_is_cut(bundle):
    predictor = EmotionPredictor(bundle)
    with pytest.raises(LineTooLongError):
        predictor.predict(Line("one " * 60))
    encoded = predictor.encode(Line("Hello"), [Line("one " * 60)])
    assert len(encoded["input_ids"]) == 32


def test_low_confidence_is_marked_uncertain(bundle):
    predictor = EmotionPredictor(bundle)
    predictor.threshold = 1.0
    assert predictor.predict(Line("Hello"))["uncertain"] is True
    predictor.threshold = 0.0
    assert predictor.predict(Line("Hello"))["uncertain"] is False


def test_threshold_is_the_lowest_step_that_reaches_the_target():
    confidence = np.array([0.35, 0.45, 0.55, 0.65])
    probabilities = np.stack([confidence, 1 - confidence - 0.3, np.full(4, 0.3)], axis=1)
    probabilities[0] = [0.35, 0.33, 0.32]
    chosen = choose_threshold(probabilities, np.array([1, 1, 0, 0]))
    assert chosen["threshold"] == 0.5
    assert chosen["validation_coverage"] == 0.5
    assert choose_threshold(probabilities, np.array([1, 1, 1, 1])) is None


def test_benchmark_reports_every_case(bundle, monkeypatch):
    monkeypatch.setattr(benchmark, "CASES", {"tiny": (Line("Hello"), [Line("one")])})
    result = benchmark.measure(EmotionPredictor(bundle), repeats=3, warmup=1, rounds=2)["tiny"]
    assert 0 < result["p50_ms"] <= result["p95_ms"]
    assert result["tokens"] > 0
