# GeoVal

[![Tests](https://github.com/Silence91169/GeoVal/actions/workflows/tests.yml/badge.svg)](https://github.com/Silence91169/GeoVal/actions/workflows/tests.yml)

GeoVal is an educational Streamlit application for exploring Bangalore property-price estimates from committed Random Forest and Decision Tree artifacts. It demonstrates a small ML inference product, model-integrity checks, interactive sensitivity analysis, and an optional LLM-written explanation.

> GeoVal is not an appraisal and does not provide financial, legal, tax, or investment advice. It has no live listings, verified comparable sales, title records, or current market feed. The underlying historical dataset is not included in this repository.

![GeoVal prediction interface](assets/image1.png)

## What is verified

- The four committed pickle files match recorded SHA-256 values before any deserialization occurs.
- The artifacts load with their recorded scikit-learn version, `1.8.0`.
- The Random Forest and Decision Tree accept the declared feature schema: `location`, `total_sqft`, `bath`, `bhk`.
- The label encoder contains 765 location strings, and the UI only permits known values.
- A deterministic regression input—Whitefield, 1,200 sq ft, 2 bath, 3 BHK—produces stable checked predictions for both models.
- The Streamlit app renders, generates a valuation, and produces local valuation notes without an API key or network request.
- Runtime dependencies are pinned and audited in CI.

These checks prove artifact integrity and application behavior. They do **not** reproduce model quality.

## Historical metric provenance

The saved notebook output reports the following results from a random 80/20 split:

| Model | Notebook-reported R² | Notebook-reported MAE |
|---|---:|---:|
| Random Forest | 76.04% | ₹23.26 lakhs |
| Decision Tree | 56.65% | ₹28.68 lakhs |

These are historical, unverified results—not current reproduced benchmarks:

- `data/housing.csv` is absent, so the split and metrics cannot be rerun from this repository.
- The current artifacts were regenerated in a later commit, without a result manifest tying their hashes to the notebook output.
- Target-derived price-per-square-foot outlier filtering occurs before the train/test split, which can make the held-out estimate optimistic.

The UI labels these values as notebook-reported. Replace them only after the source dataset is restored, preprocessing is fit on training data alone, and a result manifest records the dataset, split, code, environment, and artifact hashes.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] --> VERIFY[SHA-256 verification]
    VERIFY --> MODELS[scikit-learn 1.8 artifacts]
    UI --> FEATURES[Named pandas feature frame]
    FEATURES --> MODELS
    MODELS --> RESULT[Price estimate + illustrative sensitivity]
    RESULT --> LOCAL[Local factual notes]
    RESULT -. GROQ_API_KEY set .-> LLM[Optional Groq explanation]
```

The displayed ±10% band is an illustration, not a statistical confidence interval.

## Quick start

Requirements: Python 3.13 and Git.

```bash
git clone https://github.com/Silence91169/GeoVal.git
cd GeoVal
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

The valuation and local notes work offline. To enable an optional Groq-written explanation:

```bash
export GROQ_API_KEY="your-key"
streamlit run app.py
```

When enabled, the selected location and property inputs are sent to Groq. The API key is read from the environment, is git-ignored, and is not included in the prompt or application output.

## Tests and audit

The runtime audit reported [CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) in Pillow 13.0.0 on 25 December 2026. The advisory listed no patched release. Tests still run when the audit fails, and the audit remains a required step for a successful workflow.

```bash
python -m pip install -r requirements-dev.txt
python -m pip_audit -r requirements.txt
python -m pytest -q
```

CI repeats the runtime dependency audit and test suite on every push and pull request with read-only repository permissions and immutable action revisions.

The tests cover:

- exact checksums and rejection of modified/unregistered files before deserialization;
- model/schema compatibility and deterministic prediction fixtures;
- unknown-location rejection and working-directory-independent paths;
- offline/failure-safe explanation generation without credential leakage;
- Streamlit rendering, valuation, and local-report journeys.

## Artifact security

Python pickle can execute code while loading. GeoVal therefore verifies exact committed SHA-256 values before deserialization. If a model is intentionally retrained, review its provenance and pickle opcodes, update the result manifest, then update the allow-list in `artifacts.py` in the same reviewed change.

A static `pickletools` review on 13 December 2026 found only NumPy and scikit-learn global references in the approved artifacts. The checksum gate remains necessary because opcode review alone does not make arbitrary pickle safe.

Current approved hashes:

| Artifact | SHA-256 |
|---|---|
| `columns.pkl` | `957e263e1136849012db040ef10dabbd20fc512747252b6c2087dbf500ec31b6` |
| `decision_tree_model.pkl` | `c3592bd377891f1d1aadf47449b4a3528ae8aaa2f6a8ac87740dbd8ffa283f57` |
| `label_encoder.pkl` | `d54190b1ce5fef2b7c5df18463c18accfee561f89d7ebe19b39105511c95de2c` |
| `trained_model.pkl` | `98a7ff992a630db7f5a608542fbf0a3e5a4d97900c1ce8bb057a27219cc4a152` |

## Repository structure

```text
GeoVal/
├── app.py                         Streamlit interface
├── agent.py                       offline notes + optional Groq explanation
├── artifacts.py                   checksums, loading, schema, prediction
├── model_manifest.json            artifact/runtime and metric provenance
├── models/                        committed scikit-learn 1.8 artifacts
├── notebook/EDA_and_training.ipynb historical training notebook/output
├── tests/                         integrity, inference, agent, and UI tests
├── requirements.txt               pinned runtime dependencies
└── requirements-dev.txt           test and audit tools
```

Generated Chroma files and their unsourced static “market intelligence” were removed from the runtime path. GeoVal does not claim real-time RAG or current market knowledge.

## Deployment status

On 25 December 2026, the historical deployment at `https://geo-val.streamlit.app/` failed while loading a tree model from an older entry point. The current local app passed the prediction test.

For Streamlit Community Cloud, select this repository's `main` branch, `app.py` and Python 3.13. Use the pinned dependencies in `requirements.txt`. The serialized trees require scikit-learn 1.8.0. If an older deployment fails in `pickle.load`, check its source repository and runtime before replacing any model files. The current entry point uses `load_model_bundle()` to check each file before loading it.

## Contributors and attribution

GeoVal is a group project. Preserve the repository history and credit all contributors:

- Yash Raghubanshi — [@Yash990-bit](https://github.com/Yash990-bit)
- Shitanshu Kumar Singh — [@Silence91169](https://github.com/Silence91169)
- Shivam Dixit — [@ShivamDixit20](https://github.com/ShivamDixit20)
- Keshav Goyal — [@keshavgoel2101](https://github.com/keshavgoel2101)

No license file is currently included; do not infer licensing from an old badge.
