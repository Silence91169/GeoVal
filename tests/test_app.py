from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_renders_and_generates_a_prediction(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(str(APP)).run(timeout=90)

    assert not app.exception
    assert app.title[0].value == "🏢 Intelligent Property Price Prediction"
    assert any(metric.label == "Notebook-reported R²" for metric in app.metric)

    app.button[0].click().run(timeout=90)
    assert not app.exception
    assert any("Estimated Value" in item.value for item in app.markdown)
    assert any("not a statistical confidence interval" in item.value for item in app.caption)


def test_local_valuation_notes_need_no_external_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(str(APP)).run(timeout=90)
    app.button[1].click().run(timeout=90)

    assert not app.exception
    assert any("Valuation notes" in item.value for item in app.markdown)
    assert any("No GROQ_API_KEY" in item.value for item in app.markdown)
