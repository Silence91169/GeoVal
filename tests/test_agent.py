import agent


DETAILS = {
    "location": "Whitefield",
    "total_sqft": 1200,
    "bath": 2,
    "bhk": 3,
}


def test_local_report_requires_no_api_key_or_network(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = agent.get_advisory(DETAILS)

    assert result["predicted_price"] > 0
    assert "not an appraisal" in result["advisory_report"]
    assert "cannot recommend buying" in result["advisory_report"]
    assert any("No GROQ_API_KEY" in step for step in result["steps"])


def test_external_failure_falls_back_without_exposing_key(monkeypatch):
    secret = "test-secret-that-must-not-appear"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    def fail(*_args, **_kwargs):
        raise RuntimeError(f"provider failed with {secret}")

    monkeypatch.setattr(agent, "_llm_report", fail)
    result = agent.get_advisory(DETAILS)

    assert secret not in result["advisory_report"]
    assert secret not in " ".join(result["steps"])
    assert any("RuntimeError" in step for step in result["steps"])
    assert "not an appraisal" in result["advisory_report"]
