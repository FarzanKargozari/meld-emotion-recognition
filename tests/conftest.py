import csv
import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification

from meld_emotion.data import LABELS
from meld_emotion.modeling import configure_tokenizer

COLUMNS = ["Sr No.", "Utterance", "Speaker", "Emotion", "Sentiment", "Dialogue_ID", "Utterance_ID",
           "Season", "Episode", "StartTime", "EndTime"]


@pytest.fixture
def transcript(tmp_path):
    """A small transcript in the official CSV layout, including a gap in one dialogue's IDs."""
    rows = [
        (1, "Hi there.", "Ross", "neutral", 0, 0),
        (2, "What?!  No way…", "Rachel", "surprise", 0, 1),
        (3, "I’m so happy!", "Ross", "joy", 0, 3),
        (4, "Other dialogue.", "Joey", "neutral", 1, 0),
        (5, "Get out!", "Monica", "anger", 1, 1),
    ]
    with (tmp_path / "train_sent_emo.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for number, text, speaker, emotion, dialogue, index in rows:
            writer.writerow([number, text, speaker, emotion, "neutral", dialogue, index, 1, 1, "0", "1"])
    return tmp_path


WORDS = ["<s>", "<pad>", "</s>", "<unk>", "one", "two", "three", "four", "five", "six", "Ross", ":", "Hello"]


@pytest.fixture
def tokenizer():
    backend = Tokenizer(WordLevel({word: index for index, word in enumerate(WORDS)}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    return configure_tokenizer(PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
    ))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return RobertaForSequenceClassification(RobertaConfig(
        vocab_size=len(WORDS), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64, num_labels=len(LABELS), pad_token_id=1,
    ))


@pytest.fixture
def run(tmp_path, tokenizer, model):
    """A finished training run in the real folder layout, with a tiny random model."""
    folder = tmp_path / "run"
    model.config.id2label = dict(enumerate(LABELS))
    model.save_pretrained(folder / "model")
    tokenizer.save_pretrained(folder / "model")
    settings = {"name": "tiny", "seed": 1, "context_size": 2, "use_speakers": True, "max_length": 32}
    (folder / "config.json").write_text(json.dumps(settings))
    generator = np.random.default_rng(0)
    labels = np.arange(70) % 7
    np.savez(folder / "validation_logits.npz", labels=labels,
             logits=np.eye(7)[labels] * 3 + generator.normal(size=(70, 7)))
    return folder
