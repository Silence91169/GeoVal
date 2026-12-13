"""Integrity-checked access to GeoVal's committed model artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


MODEL_DIR = Path(__file__).resolve().parent / "models"
EXPECTED_SHA256 = {
    "columns.pkl": "957e263e1136849012db040ef10dabbd20fc512747252b6c2087dbf500ec31b6",
    "decision_tree_model.pkl": "c3592bd377891f1d1aadf47449b4a3528ae8aaa2f6a8ac87740dbd8ffa283f57",
    "label_encoder.pkl": "d54190b1ce5fef2b7c5df18463c18accfee561f89d7ebe19b39105511c95de2c",
    "trained_model.pkl": "98a7ff992a630db7f5a608542fbf0a3e5a4d97900c1ce8bb057a27219cc4a152",
}
EXPECTED_COLUMNS = ["location", "total_sqft", "bath", "bhk"]


class ArtifactIntegrityError(RuntimeError):
    """Raised before deserialization when an artifact is missing or changed."""


@dataclass(frozen=True)
class ModelBundle:
    random_forest: object
    decision_tree: object
    label_encoder: object
    columns: list[str]


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_pickle(name: str, *, model_dir: Path = MODEL_DIR):
    """Verify the committed artifact before invoking unsafe pickle machinery."""
    if name not in EXPECTED_SHA256:
        raise ArtifactIntegrityError(f"No approved checksum is registered for {name}")

    path = model_dir / name
    try:
        actual = file_sha256(path)
    except FileNotFoundError as exc:
        raise ArtifactIntegrityError(f"Required model artifact is missing: {name}") from exc

    expected = EXPECTED_SHA256[name]
    if actual != expected:
        raise ArtifactIntegrityError(
            f"Refusing to deserialize {name}: expected SHA-256 {expected}, got {actual}"
        )

    with path.open("rb") as handle:
        return pickle.load(handle)


@lru_cache(maxsize=1)
def load_model_bundle() -> ModelBundle:
    bundle = ModelBundle(
        random_forest=load_verified_pickle("trained_model.pkl"),
        decision_tree=load_verified_pickle("decision_tree_model.pkl"),
        label_encoder=load_verified_pickle("label_encoder.pkl"),
        columns=list(load_verified_pickle("columns.pkl")),
    )
    if bundle.columns != EXPECTED_COLUMNS:
        raise ArtifactIntegrityError(
            f"Unexpected feature schema: {bundle.columns!r}; expected {EXPECTED_COLUMNS!r}"
        )
    for name, model in (
        ("trained_model.pkl", bundle.random_forest),
        ("decision_tree_model.pkl", bundle.decision_tree),
    ):
        if list(getattr(model, "feature_names_in_", [])) != EXPECTED_COLUMNS:
            raise ArtifactIntegrityError(f"{name} does not match the expected feature schema")
    return bundle


def feature_frame(
    label_encoder,
    columns: list[str],
    *,
    location: str,
    total_sqft: float,
    bath: int,
    bhk: int,
) -> pd.DataFrame:
    if columns != EXPECTED_COLUMNS:
        raise ValueError("Model feature columns are not supported")
    if location not in label_encoder.classes_:
        raise ValueError(f"Unknown location: {location}")

    values = (float(total_sqft), int(bath), int(bhk))
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Property inputs must be finite numbers")
    if total_sqft <= 0 or bath <= 0 or bhk <= 0:
        raise ValueError("Square footage, bathrooms, and bedrooms must be positive")

    location_code = int(label_encoder.transform([location])[0])
    return pd.DataFrame(
        [[location_code, float(total_sqft), int(bath), int(bhk)]],
        columns=columns,
    )


def predict_price(
    model,
    label_encoder,
    columns: list[str],
    *,
    location: str,
    total_sqft: float,
    bath: int,
    bhk: int,
) -> float:
    features = feature_frame(
        label_encoder,
        columns,
        location=location,
        total_sqft=total_sqft,
        bath=bath,
        bhk=bhk,
    )
    prediction = float(model.predict(features)[0])
    if not np.isfinite(prediction):
        raise ValueError("Model returned a non-finite prediction")
    return prediction
