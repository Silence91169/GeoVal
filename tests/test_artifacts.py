import json
from pathlib import Path

import pytest

import artifacts
from artifacts import (
    ArtifactIntegrityError,
    EXPECTED_COLUMNS,
    EXPECTED_SHA256,
    MODEL_DIR,
    file_sha256,
    load_model_bundle,
    load_verified_pickle,
    predict_price,
)


def test_committed_artifact_hashes_match_allowlist():
    assert {path.name for path in MODEL_DIR.glob("*.pkl")} == set(EXPECTED_SHA256)
    for name, expected in EXPECTED_SHA256.items():
        assert file_sha256(MODEL_DIR / name) == expected


def test_model_manifest_matches_runtime_contract():
    manifest_path = Path(__file__).resolve().parents[1] / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text())

    assert manifest["artifacts"] == EXPECTED_SHA256
    assert manifest["artifact_runtime"]["feature_columns"] == EXPECTED_COLUMNS
    assert manifest["artifact_runtime"]["scikit_learn"] == "1.8.0"
    assert manifest["historical_evaluation"]["status"] == "reported_not_reproduced"


def test_tampered_artifact_is_rejected_before_deserialization(tmp_path: Path, monkeypatch):
    name = "columns.pkl"
    payload = (MODEL_DIR / name).read_bytes()
    (tmp_path / name).write_bytes(payload + b"tampered")

    def unexpected_load(_handle):
        raise AssertionError("pickle.load must not run for a modified artifact")

    monkeypatch.setattr(artifacts.pickle, "load", unexpected_load)

    with pytest.raises(ArtifactIntegrityError, match="Refusing to deserialize"):
        load_verified_pickle(name, model_dir=tmp_path)


def test_unregistered_artifact_is_rejected(tmp_path: Path):
    with pytest.raises(ArtifactIntegrityError, match="No approved checksum"):
        load_verified_pickle("unknown.pkl", model_dir=tmp_path)


def test_bundle_schema_and_deterministic_predictions():
    load_model_bundle.cache_clear()
    bundle = load_model_bundle()

    assert bundle.columns == EXPECTED_COLUMNS
    assert len(bundle.label_encoder.classes_) == 765
    assert "Whitefield" in bundle.label_encoder.classes_

    common = dict(
        label_encoder=bundle.label_encoder,
        columns=bundle.columns,
        location="Whitefield",
        total_sqft=1200,
        bath=2,
        bhk=3,
    )
    assert predict_price(bundle.random_forest, **common) == pytest.approx(61.53394580072703)
    assert predict_price(bundle.decision_tree, **common) == pytest.approx(62.25666666666666)


def test_unknown_location_fails_closed():
    bundle = load_model_bundle()
    with pytest.raises(ValueError, match="Unknown location"):
        predict_price(
            bundle.random_forest,
            bundle.label_encoder,
            bundle.columns,
            location="Not A Training Location",
            total_sqft=1200,
            bath=2,
            bhk=3,
        )


def test_model_paths_do_not_depend_on_working_directory(monkeypatch, tmp_path: Path):
    load_model_bundle.cache_clear()
    monkeypatch.chdir(tmp_path)
    bundle = load_model_bundle()
    assert bundle.columns == EXPECTED_COLUMNS
