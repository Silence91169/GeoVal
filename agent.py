"""Optional explanatory report generation for a GeoVal prediction.

The core valuation is local and deterministic. If GROQ_API_KEY is configured,
an external language model may rewrite the explanation; it receives no secrets
and is explicitly told that no live market data is available.
"""

from __future__ import annotations

import os
from typing import Any

from groq import Groq

from artifacts import load_model_bundle, predict_price


DISCLAIMER = (
    "Educational model output only—not financial, legal, tax, or investment advice. "
    "The estimate is based on a historical Bangalore housing dataset that is not "
    "included in this repository and may not reflect current market conditions."
)


def _local_report(details: dict[str, Any], price: float) -> str:
    return f"""## Valuation notes

- **Model estimate:** ₹{price:.2f} lakhs
- **Location:** {details['location']}
- **Configuration:** {details['bhk']} BHK, {details['bath']} bath
- **Area:** {details['total_sqft']:,.0f} sq ft

This is a model estimate, not an appraisal. GeoVal has no live listings, verified
comparables, title records, or current market feed, so it cannot recommend buying,
selling, holding, or investing in this property.

**Disclaimer:** {DISCLAIMER}
"""


def _llm_report(details: dict[str, Any], price: float, api_key: str) -> str:
    prompt = f"""Explain this historical-model estimate in concise Markdown.

Location: {details['location']}
Area: {details['total_sqft']} sq ft
Configuration: {details['bhk']} BHK, {details['bath']} bath
Model estimate: ₹{price:.2f} lakhs

GeoVal has no live market feed or verified comparable sales. Do not invent market
facts, appreciation rates, legal conclusions, or confidence intervals. Do not issue
a buy/sell/hold/invest recommendation. End with this exact disclaimer:
{DISCLAIMER}
"""
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=700,
    )
    return completion.choices[0].message.content


def get_advisory(details: dict[str, Any]) -> dict[str, Any]:
    bundle = load_model_bundle()
    price = predict_price(
        bundle.random_forest,
        bundle.label_encoder,
        bundle.columns,
        location=str(details["location"]),
        total_sqft=float(details["total_sqft"]),
        bath=int(details["bath"]),
        bhk=int(details["bhk"]),
    )
    steps = [f"Verified local model estimate: ₹{price:.2f} lakhs"]
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        steps.append("No GROQ_API_KEY configured; generated a local factual report")
        return {
            "predicted_price": price,
            "advisory_report": _local_report(details, price),
            "steps": steps,
        }

    try:
        report = _llm_report(details, price, api_key)
        steps.append("Optional Groq explanation generated")
    except Exception as exc:
        steps.append(f"External explanation unavailable ({type(exc).__name__}); used local report")
        report = _local_report(details, price)
    return {"predicted_price": price, "advisory_report": report, "steps": steps}
