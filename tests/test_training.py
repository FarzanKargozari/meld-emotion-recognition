"""Exercise the real training and inference code on a tiny random model, offline."""

import numpy as np
import pytest
import torch

from meld_emotion.data import LABELS
from meld_emotion.modeling import encode
from meld_emotion.predict import EmotionPredictor, Line
from meld_emotion.train import train_epoch


def test_truncation_keeps_the_target_and_newest_context(tokenizer):
    encoded = encode(tokenizer, "one two three four five six", "Hello", max_length=8)
    words = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    assert len(words) == 8
    assert words[-2] == "Hello"
    assert "six" in words
    assert "one" not in words


def test_training_lowers_the_loss(model):
    inputs = torch.tensor([[0, 4, 5, 2], [0, 6, 7, 2], [0, 8, 9, 2], [0, 4, 6, 2]])
    labels = torch.tensor([0, 1, 2, 3])
    loader = [{"input_ids": inputs, "attention_mask": torch.ones_like(inputs), "labels": labels}
              for _ in range(4)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    criterion = torch.nn.CrossEntropyLoss()
    def run():
        return train_epoch(model, [dict(batch) for batch in loader], optimizer, scheduler,
                                  criterion, torch.device("cpu"), 1.0)
    first = run()
    for _ in range(10):
        last = run()
    assert last < first


def test_accumulation_updates_once_per_group(model):
    loader = tiny_loader(5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    train_epoch(model, loader, optimizer, scheduler, torch.nn.CrossEntropyLoss(), torch.device("cpu"), 1.0, 2)
    assert scheduler.last_epoch == 3


def tiny_loader(batches):
    inputs = torch.tensor([[0, 4, 5, 2], [0, 6, 7, 2]])
    labels = torch.tensor([0, 1])
    return [{"input_ids": inputs, "attention_mask": torch.ones_like(inputs), "labels": labels}
            for _ in range(batches)]


def test_invalid_batch_is_skipped_and_weights_stay_finite(model):
    calls = []
    def criterion(logits, labels):
        calls.append(1)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return loss * float("nan") if len(calls) == 2 else loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    loss = train_epoch(model, tiny_loader(4), optimizer, scheduler, criterion, torch.device("cpu"), 1.0)
    assert np.isfinite(loss)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


def test_repeated_invalid_batches_stop_training(model):
    criterion = lambda logits, labels: logits.sum() * float("nan")  # noqa: E731
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        train_epoch(model, tiny_loader(8), optimizer, scheduler, criterion, torch.device("cpu"), 1.0)


def test_saved_run_predicts_end_to_end(run):
    predictor = EmotionPredictor(run, "cpu")
    history, target = predictor.render(Line("Hello", "Ross"), [Line("one"), Line("two"), Line("three")])
    assert history == "Speaker: two Speaker: three"
    assert target == "Ross: Hello"

    result = predictor.predict(Line("Hello", "Ross"), [Line("one")])
    assert result["emotion"] in LABELS
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert result["confidence"] == max(result["probabilities"].values())
