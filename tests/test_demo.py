"""Drive the real demo page with a tiny random model."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from meld_emotion.bundle import export_bundle  # noqa: E402

PAGE = Path(__file__).resolve().parents[1] / "app" / "demo.py"


def test_demo_explains_a_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MELD_RUN", str(tmp_path / "missing"))
    page = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not page.exception
    assert "No model found" in page.warning[0].value


def test_demo_answers_and_abstains(monkeypatch, tmp_path, run):
    export_bundle(run, tmp_path / "bundle")
    monkeypatch.setenv("MELD_RUN", str(tmp_path / "bundle"))
    page = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not page.exception
    page.slider[0].set_value(0.0).run()
    assert "confident" in page.subheader[0].value
    page.slider[0].set_value(1.0).run()
    assert page.subheader[0].value == "Not sure"
    page.selectbox[0].select("The results").run()
    assert not page.exception
    assert any("I got in!" in item.value for item in page.text)
